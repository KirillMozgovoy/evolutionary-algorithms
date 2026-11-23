"""Reproduce every submitted experiment; run from the project root."""
import argparse
from lab1.main import experiments as lab1
from lab2.main import experiments as lab2
from lab3.main import experiments as lab3
from lab4.main import experiments as lab4

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--lab',type=int,choices=[1,2,3,4]); args=parser.parse_args()
    for number,run in enumerate((lab1,lab2,lab3,lab4),1):
        if args.lab is None or args.lab==number:
            print(f'Running lab {number}',flush=True); run()
