"""Run one registered B01 articulated task through the existing Astra broker."""
import argparse
from pathlib import Path
from b01_task_catalog import ARTICULATED_IDS
from components_board_run import run_episode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip',type=int,choices=ARTICULATED_IDS,required=True)
    p.add_argument('--mode',choices=['astra','reference','no-action','wrong-action'],default='astra')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--render',action='store_true')
    run_episode(p.parse_args())


if __name__=='__main__':main()
