"""CPU-only Pillow compositor for videos of sensor-driven robot policies.

The large third-person view is accompanied by the exact image most recently
submitted to the model. An optional second camera panel shows a newer live
robot view, explicitly labelled as a preview rather than another model input.
Images are fitted without cropping or changing their contents. This module
does not capture images, advance physics, call a model, or encode video.

Example::

    compositor = RobotVideoCompositor(model_label="GPT-6 Astra")
    frame = compositor.compose(
        third_person=Image.fromarray(third_person_rgb),
        inference_input=Image.fromarray(last_submitted_rgb),
        simulation_time_s=12.5,
        inference_count=4,
        input_time_s=12.0,
        command="Reach toward the notebook with the right hand.",
        live_robot_view=Image.fromarray(current_robot_rgb),
        live_time_s=12.5,
    )
    encoder.stdin.write(frame.tobytes())  # RGB24, compositor.size

1920 x 1080 is recommended when showing both robot-camera panels. 1920 x 720
is also supported, with smaller camera panels. Callers own the source images
and must keep the submitted-input snapshot unchanged until the next inference.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


_BACKGROUND = (13, 18, 26)
_PANEL = (23, 31, 42)
_IMAGE_BACKGROUND = (8, 12, 18)
_FOREGROUND = (240, 245, 250)
_MUTED = (173, 188, 205)
_INPUT = (103, 211, 190)
_LIVE = (255, 205, 127)


class RobotVideoCompositor:
    """Render one RGB frame while keeping input provenance visible.

    ``inference_count`` is the number of completed model inferences (one-based
    during action execution). ``input_time_s`` is the simulation timestamp of
    the displayed submitted image, not the inference completion wall time.
    ``command`` should be a concise description of the command being executed.
    Longer descriptions are wrapped and ellipsized only for this display.
    """

    def __init__(
        self,
        size: tuple[int, int] = (1920, 1080),
        *,
        model_label: str = "GPT-6 Astra",
        task_label: str = "Task 1 / Persona A",
        font_path: str | Path | None = None,
    ):
        if (len(size) != 2 or any(not isinstance(value, int) for value in size)
                or size[0] < 1280 or size[1] < 720
                or any(value % 2 for value in size)):
            raise ValueError("Use even video dimensions of at least 1280 x 720")
        self.size = tuple(size)
        self.model_label = str(model_label)
        self.task_label = str(task_label)
        self.scale = min(size[0] / 1920, size[1] / 1080)
        self.pad = max(12, round(16 * self.scale))
        self.font_path = str(font_path) if font_path else None
        if self.font_path and not Path(self.font_path).is_file():
            raise FileNotFoundError(self.font_path)

    @lru_cache(maxsize=32)
    def _font(self, size: int, cjk: bool = False):
        actual_size = max(12, round(size * self.scale))
        candidates = [self.font_path] if self.font_path else []
        if cjk:
            candidates.extend([
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            ])
        candidates.extend([
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ])
        for candidate in candidates:
            try:
                return ImageFont.truetype(candidate, actual_size)
            except (OSError, TypeError):
                pass
        return ImageFont.load_default()

    def _text_font(self, text: str, size: int):
        return self._font(size, any("\u2e80" <= char <= "\uffef" for char in text))

    @staticmethod
    def _shorten(draw, text: str, font, width: int) -> str:
        text = " ".join(str(text).split())
        if draw.textlength(text, font=font) <= width:
            return text
        while text and draw.textlength(text + "...", font=font) > width:
            text = text[:-1]
        return text.rstrip() + "..."

    def _paragraph(self, draw, text, xy, width, *, size=28, lines=2, fill=_FOREGROUND):
        text = " ".join(str(text).split())
        font = self._text_font(text, size)
        # Character-level wrapping also handles Chinese and long unbroken names.
        wrapped, current = [], ""
        for char in text:
            if current and draw.textlength(current + char, font=font) > width:
                split = current.rfind(" ")
                if split >= len(current) // 2:
                    wrapped.append(current[:split])
                    current = current[split + 1:] + char
                else:
                    wrapped.append(current)
                    current = char
            else:
                current += char
        if current:
            wrapped.append(current)
        if len(wrapped) > lines:
            wrapped = wrapped[:lines]
            wrapped[-1] = self._shorten(draw, wrapped[-1] + " ...", font, width)
        line_height = max(16, round(size * self.scale * 1.3))
        for index, line in enumerate(wrapped):
            draw.text((xy[0], xy[1] + index * line_height), line, font=font, fill=fill)

    def _image_panel(self, canvas, box, image, title, subtitle, *, accent=_MUTED):
        draw = ImageDraw.Draw(canvas)
        x, y, width, height = box
        pad = self.pad
        draw.rounded_rectangle((x, y, x + width, y + height), radius=8, fill=_PANEL)
        title_height = max(27, round(36 * self.scale))
        subtitle_height = max(27, round(34 * self.scale))
        font = self._text_font(title, 19)
        draw.text((x + pad, y + 8), self._shorten(draw, title, font, width - 2 * pad),
                  font=font, fill=accent)
        area = (x + pad, y + title_height, width - 2 * pad,
                height - title_height - subtitle_height)
        draw.rectangle((area[0], area[1], area[0] + area[2], area[1] + area[3]),
                       fill=_IMAGE_BACKGROUND)
        if image is None:
            self._paragraph(draw, "No camera frame supplied", (area[0] + pad, area[1] + pad),
                            area[2] - 2 * pad, size=21, fill=_MUTED)
        else:
            if not isinstance(image, Image.Image):
                raise TypeError("Camera images must be PIL.Image.Image objects")
            fitted = ImageOps.contain(image.convert("RGB"), (area[2], area[3]),
                                      method=Image.Resampling.LANCZOS)
            canvas.paste(fitted, (area[0] + (area[2] - fitted.width) // 2,
                                 area[1] + (area[3] - fitted.height) // 2))
        font = self._text_font(subtitle, 18)
        draw.text((x + pad, y + height - subtitle_height + 5),
                  self._shorten(draw, subtitle, font, width - 2 * pad),
                  font=font, fill=_MUTED)

    def compose(
        self,
        *,
        third_person: Image.Image,
        inference_input: Image.Image | None,
        simulation_time_s: float,
        inference_count: int,
        command: str,
        input_time_s: float | None = None,
        live_robot_view: Image.Image | None = None,
        live_time_s: float | None = None,
        instruction: str = "",
        status: str = "Fixed base | Simulation time; inference waits omitted",
    ) -> Image.Image:
        """Return a new RGB image without mutating any camera input image."""
        if not isinstance(third_person, Image.Image):
            raise TypeError("third_person must be a PIL.Image.Image")
        if (not math.isfinite(simulation_time_s) or simulation_time_s < 0
                or not isinstance(inference_count, int) or inference_count < 0):
            raise ValueError("Use a finite nonnegative simulation time and integer inference count")
        if inference_input is not None and input_time_s is None:
            raise ValueError("input_time_s is required for the submitted input snapshot")
        for label, timestamp in (("input_time_s", input_time_s), ("live_time_s", live_time_s)):
            if timestamp is not None and (not math.isfinite(timestamp) or timestamp < 0
                                           or timestamp > simulation_time_s + 1e-6):
                raise ValueError(label + " must be a finite simulation timestamp no later than this frame")
        if live_robot_view is not None and live_time_s is None:
            raise ValueError("live_time_s is required for the live camera preview")

        width, height = self.size
        pad = self.pad
        header = max(54, round(66 * self.scale))
        footer = max(124, round(172 * self.scale))
        content_y = header + pad
        content_height = height - content_y - footer - 2 * pad
        side_width = round(width * .245)
        left_width = width - side_width - 3 * pad
        side_x = 2 * pad + left_width
        canvas = Image.new("RGB", self.size, _BACKGROUND)
        draw = ImageDraw.Draw(canvas)
        title = f"{self.model_label}  |  {self.task_label}"
        title_font = self._text_font(title, 31)
        right_text = f"Sim {simulation_time_s:05.2f}s  |  Inference {inference_count:02d}"
        right_font = self._font(25)
        right_width = round(draw.textlength(right_text, font=right_font))
        draw.text((pad, round(16 * self.scale)),
                  self._shorten(draw, title, title_font, width - right_width - 4 * pad),
                  font=title_font, fill=_FOREGROUND)
        draw.text((width - right_width - pad, round(20 * self.scale)), right_text,
                  font=right_font, fill=_INPUT)

        self._image_panel(canvas, (pad, content_y, left_width, content_height), third_person,
                          "THIRD PERSON | PHYSICS SIMULATION",
                          "Robot motion and task scene", accent=_FOREGROUND)
        snapshot_subtitle = (f"Submitted at sim {input_time_s:.2f}s | Latest model input"
                             if input_time_s is not None else "No image submitted yet")
        if live_robot_view is not None:
            panel_height = (content_height - pad) // 2
            self._image_panel(canvas, (side_x, content_y, side_width, panel_height),
                              inference_input, "ROBOT CAMERA | MODEL INPUT", snapshot_subtitle,
                              accent=_INPUT)
            self._image_panel(canvas, (side_x, content_y + panel_height + pad,
                                      side_width, content_height - panel_height - pad),
                              live_robot_view, "ROBOT CAMERA | LIVE PREVIEW",
                              f"Sim {live_time_s:.2f}s | Display only, not a new input", accent=_LIVE)
        else:
            self._image_panel(canvas, (side_x, content_y, side_width, content_height),
                              inference_input, "ROBOT CAMERA | MODEL INPUT", snapshot_subtitle,
                              accent=_INPUT)

        footer_y = content_y + content_height + pad
        draw.rounded_rectangle((pad, footer_y, width - pad, height - pad), radius=8, fill=_PANEL)
        draw.text((2 * pad, footer_y + pad), "MODEL COMMAND", font=self._font(18), fill=_INPUT)
        self._paragraph(draw, command or "Waiting for a model command.",
                        (2 * pad, footer_y + pad + round(27 * self.scale)),
                        width - 4 * pad, size=28, lines=2)
        bottom_font = self._font(18)
        if instruction:
            label = "Task instruction: " + " ".join(instruction.split())
            instruction_font = self._text_font(label, 18)
            draw.text((2 * pad, height - 2 * pad - round(47 * self.scale)),
                      self._shorten(draw, label, instruction_font, width - 4 * pad),
                      font=instruction_font, fill=_MUTED)
        draw.text((2 * pad, height - 2 * pad - round(22 * self.scale)),
                  self._shorten(draw, status, bottom_font, width - 4 * pad),
                  font=bottom_font, fill=_MUTED)
        return canvas
