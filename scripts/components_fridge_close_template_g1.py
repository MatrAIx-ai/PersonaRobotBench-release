"""Own-source metadata over private immutable512 native mechanics."""
from pathlib import Path
import native_fridge_close_source_equivalence as source_adapter


def main():
    job=Path(__file__).resolve().parents[1]
    source_adapter.install_private_imports(job)
    import components_fridge_close_g1_astra as shared
    return shared.main(source_adapter=source_adapter,job_root=job)


if __name__=='__main__':raise SystemExit(main())
