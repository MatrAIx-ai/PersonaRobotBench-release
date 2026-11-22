"""Compose procedural board fixtures with the verified original ActionSense bundle."""
import sys
from pathlib import Path
from build_source_pour_fixture import main

if __name__=='__main__':
    if '--numbers' not in sys.argv:sys.argv+=['--numbers','177','197']
    if '--fixture-root' not in sys.argv:sys.argv+=['--fixture-root',str(Path(__file__).resolve().parents[1]/'motion_player/source_locked/clear_board')]
    main()
