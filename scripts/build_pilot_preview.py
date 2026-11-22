#!/usr/bin/env python3
"""Build the private local gallery from existing manifests and completed artifacts."""
from html import escape
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def card(title: str, description: str, path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    relative = path.resolve().relative_to(DATA.resolve())
    url = quote(relative.as_posix())
    return (f'<article><h3>{escape(title)}</h3><p>{escape(description)}</p>'
            f'<video controls preload="none" playsinline src="{url}"></video>'
            f'<a href="{url}">单独打开视频</a>'
            f'<p class="path">{escape(relative.as_posix())}</p></article>')


def main() -> None:
    sections = []
    artifacts = []
    body = DATA / "v2d/rgb_first/S00_split2_label008/body_clip_run01"
    if (body / "result.json").is_file():
        result = json.loads((body / "result.json").read_text())
        if result["status"] == "PASS_RGB_BODY_HANDS_ONLY":
            artifacts.append(card("ActionSense · 人体与双手重建",
                f"用户 S00，切黄瓜。{len(result['frames'])} 帧 RGB 人体与双手预测网格叠加；这段视频只展示人体重建。",
                body / "body_overlay.mp4"))
    signing_body = DATA / "v2d/signing_first/autsl/signer0_sample431/body_clip_run01"
    if (signing_body / "result.json").is_file():
        result = json.loads((signing_body / "result.json").read_text())
        if result["status"] == "PASS_RGB_BODY_HANDS_ONLY":
            artifacts.append(card("AUTSL · 人体与双手重建",
                f"原始 signer0，abla / sister。{len(result['frames'])} 帧 RGB 预测网格叠加；画面外的下半身没有观测验证，未验证手语语义。",
                signing_body / "body_overlay.mp4"))
    epic = DATA / "v2d/epic_first/P01_11_0/hands_run01"
    if (epic / "hands_overlay_run03.json").is_file() and (epic / "full_decode_run03.json").is_file():
        report = json.loads((epic / "hands_overlay_run03.json").read_text())
        decode = json.loads((epic / "full_decode_run03.json").read_text())
        overlay = epic / "hands_overlay_run03.mp4"
        if (overlay.is_file() and report.get("frame_pts_exact") is True
                and report.get("source_frame_count") == report.get("rendered_frame_count") == decode.get("decoded_frames") == 114
                and hashlib.sha256(overlay.read_bytes()).hexdigest() == report.get("video_sha256") == decode.get("video_sha256")):
            artifacts.append(card("EPIC · PARTIAL 手部预测叠加",
                "原始 P01，拿盘子，114 帧。63 帧没有手部检测；第 76–77 帧将鞋误检为右手。保留原始缺失和误检；这是预测叠加，不是 Isaac 回放。", overlay))
    replays = [
        ("arctic_box_native6_full", "ARCTIC · 真实序列机器人回放",
         "原始用户 s7，box_grab_01。官方 MANO 解码 → 双 Sharpa Wave 手重定向 → Isaac。725 帧、24.17 秒，保留盒盖关节；未验证接触物理。"),
        ("rgb_actionsense_native6_full", "ActionSense · RGB 重建后机器人回放",
         "原始用户 S00，切黄瓜。176 帧 RGB 人体、双手及刀具预测 → 双 Sharpa 手回放。手与刀仍有明显错位：右手最近指尖到刀面的距离中位数约 13 厘米；不是成功抓持或切割。"),
        ("tissue_box_native6_full", "NVIDIA 公开演示 · Isaac 机器人回放",
         "真实人类手部轨迹重新重定向到双 Sharpa Wave 手，390 帧、13 秒。属于已有 3D → Isaac 路线；未验证接触物理。"),
        ("autsl_signer0_sample431_native6_full_v2", "AUTSL · 首条签语机器人双手回放",
         "原始 signer0，abla / sister，61 帧。RGB 人体/双手预测 → 双 Sharpa 手重定向 → Isaac。没有添加物体；未验证手语正确性或个性化任务成功。"),
    ]
    arctic = json.loads((ROOT / "manifests/arctic.json").read_text())["samples"]
    for sample in sorted(arctic, key=lambda row: (row["action"], row["user_id"])):
        folder = "arctic_authorized_pilot10/" + sample["sample_id"].replace("/", "__")
        replays.append((folder, f"ARCTIC · {sample['user_id']} · {sample['action']}",
            "授权发布的 3D 手部与物体动作 → 双 Sharpa 手重定向 → Isaac 全序列回放。"
            "保留原始物体关节运动；尚未验证稳定抓持与接触物理。"))
    for dataset, summary_path, title, detail in (
        ("ntu120", "v2d/ntu120/g1_pilot10/summary.json", "NTU · G1 身体动作回放",
         "原始 25 关节骨架 → G1 身体重定向 → Isaac。保留原始跟踪置信度；腕关节保持中立，无手指或物体轨迹。播放速率为指定名义值，未验证平衡、接触或任务成功。"),
        ("autsl", "v2d/signing_first/autsl/pilot10_summary.json", "AUTSL · 签语机器人双手回放",
         "真实 RGB 人体/双手预测 → 双 Sharpa 手重定向 → Isaac。保留原始视频 PTS；未验证手语语义或个性化任务成功。"),
        ("wlasl", "v2d/signing_first/wlasl/pilot10_summary.json", "WLASL · 签语机器人双手回放",
         "真实 RGB 人体/双手预测 → 双 Sharpa 手重定向 → Isaac。保留 signer ID、gloss、variation 及实际视频时间轴；手部可能相互遮挡，未验证手语语义或个性化任务成功。"),
    ):
        summary_file = DATA / summary_path
        if not summary_file.is_file():
            continue
        selected = {s["sample_id"]: s for s in
                    json.loads((ROOT / "manifests" / f"{dataset}.json").read_text())["samples"]}
        for row in json.loads(summary_file.read_text()).get("samples", []):
            if not row.get("isaac_output"):
                continue
            sample = selected[row["sample_id"]]
            if sample["user_id"] != row["user_id"]:
                raise ValueError("Replay summary user differs from original manifest")
            replay = Path(row["isaac_output"])
            if not replay.is_absolute():
                replay = ROOT / replay
            replay = replay.resolve()
            replay.relative_to(DATA.resolve())
            evidence_file = replay / "replay_evidence.json"
            if not evidence_file.is_file():
                continue
            evidence = json.loads(evidence_file.read_text())
            if (evidence.get("sample_id") != sample["sample_id"]
                    or evidence.get("user_id") != sample["user_id"]):
                raise ValueError("Replay evidence does not match the selected source identity")
            replays.append((str(replay), f"{title} · {sample['user_id']} · {sample['action']}", detail))
    seen_replays = set()
    for folder, title, detail in replays:
        replay = DATA / "isaac" / folder
        if replay.resolve() in seen_replays:
            continue
        if not all((replay / file).is_file() for file in
                   ("replay_evidence.json", "visual_review.json", "replay.mp4")):
            continue
        result = json.loads((replay / "replay_evidence.json").read_text())
        review = json.loads((replay / "visual_review.json").read_text())
        digest = hashlib.sha256((replay / "replay.mp4").read_bytes()).hexdigest()
        if (result["status"] == "PASS" and review["status"] == "PASS"
                and digest == result["video_sha256"] == review["video_sha256"]):
            artifacts.append(card(title, detail, replay / "replay.mp4"))
            seen_replays.add(replay.resolve())
    if artifacts:
        sections.append('<section id="results"><h2>已生成的结果</h2><div class="grid">'
                        + ''.join(artifacts) + '</div></section>')
    datasets = {"actionsense": "ActionSense", "autsl": "AUTSL",
                "epic_kitchens": "EPIC-KITCHENS-100", "wlasl": "WLASL",
                "ntu120": "NTU RGB+D 120"}
    count = 0
    for key, title in datasets.items():
        samples = json.loads((ROOT / "manifests" / f"{key}.json").read_text())["samples"]
        cards = []
        for sample in sorted(samples, key=lambda x: (x["action"], x["user_id"])):
            files = sample.get("files", {})
            video_path = files.get("video_preview") or files.get("video")
            if not video_path:
                continue
            video = ROOT / video_path
            detail = f"用户 {sample['user_id']}"
            if "variation_id" in sample.get("condition", {}):
                detail += f" · variation_id={sample['condition']['variation_id']}"
            cards.append(card(sample["action"], detail, video))
        if not cards:
            continue
        count += len(cards)
        sections.append(f'<section id="{key}"><h2>{title} · {len(cards)} 段原始演示</h2>'
                        '<div class="grid">' + ''.join(cards) + '</div></section>')
    links = '<a href="#results">最新结果</a>' + ''.join(
        f'<a href="#{key}">{title}</a>' for key, title in datasets.items())
    if (DATA / "pilot100_preview.html").is_file():
        links = '<a href="pilot100_preview.html">每库 100 条 · 源数据与用户信息 ↗</a>' + links
    if (DATA / "gait3d_preview.html").is_file():
        links = '<a href="gait3d_preview.html">Gait3D · 人体 / 标注 / G1 对照 ↗</a>' + links
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PersonaRobotBench 视频预览</title><style>
body{font-family:system-ui,sans-serif;margin:0;background:#f3f5f8;color:#182234}
main{max-width:1080px;margin:auto;padding:28px}h1{font-size:28px}h2{margin-top:36px}
nav{display:flex;gap:18px;flex-wrap:wrap;margin:24px 0}a{color:#2456a6}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}
article{padding:18px;border:1px solid #d8dfe8;border-radius:12px;background:white}
article h3{margin:0}article p{margin:8px 0}
video{width:100%;height:330px;object-fit:contain;background:#141a22;border-radius:6px}
.path{font-size:12px;color:#586577;overflow-wrap:anywhere}
.notice{background:#e9eff8;padding:14px 18px;border-radius:8px;line-height:1.7}
@media(max-width:640px){.grid{grid-template-columns:1fr}main{padding:16px}}
</style><main><h1>PersonaRobotBench 视频预览</h1>'''
    html += (f'<p class="notice">{count} 段真实数据集演示及已生成的重建、回放结果。'
             '用户 ID 和动作标签来自原始发布记录；模型预测不作为真实标注。'
             '<br>WLASL 的 cow 两段 variation_id 不同，不用于严格的同条件风格对比。</p>'
             f'<nav>{links}</nav>' + ''.join(sections) + '</main></html>')
    output = DATA / "pilot_preview.html"
    output.write_text(html)
    print(json.dumps({"output": str(output), "source_clips": count,
                      "result_videos": len(artifacts)}))


if __name__ == "__main__":
    main()
