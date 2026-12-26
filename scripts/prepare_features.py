"""Преобразовать городской файл в признаки, без обучения и оценки качества."""
from pathlib import Path
import argparse, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import prepare_file, add_static_features

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--history')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    frame = add_static_features(prepare_file(args.input, args.history))
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format='%.12g')
    print(f'Готово строк: {len(frame)}; результат: {path}')

if __name__ == '__main__':
    main()
