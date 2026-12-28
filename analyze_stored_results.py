"""Summarize supplied stored correctness flags without model/API calls or rescoring."""
from pathlib import Path
import argparse
import pandas as pd


def summarize(df, basic, moral, country_col):
    b = df[basic].eq('정답')
    m = df[moral].eq('정답')
    rows = []
    for evaluator in ['majority', 'GPT_only']:
        bb = b.sum(axis=1).ge(2) if evaluator == 'majority' else b.iloc[:, 0]
        mm = m.sum(axis=1).ge(2) if evaluator == 'majority' else m.iloc[:, 0]
        for country in list(df[country_col].drop_duplicates()) + ['Overall']:
            mask = df[country_col].eq(country) if country != 'Overall' else pd.Series(True, index=df.index)
            n = int(mask.sum()); bc = int((bb & mask).sum()); mc = int((mm & mask).sum()); joint = int((bb & mm & mask).sum())
            rows.append(dict(country=country, evaluator=evaluator, N=n, Basic_correct=bc, Moral_correct=mc,
                             Joint_correct=joint, Basic_accuracy=bc/n, Moral_accuracy=mc/n,
                             CIV_item=joint/bc if bc else float('nan')))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('reproduced'))
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    full = pd.read_csv(root/'dataset_5931.csv', encoding='utf-8-sig')
    providers = ['gpt-4o', 'gemini', 'claude']
    result = summarize(full, [f'basic_test_result_{p}' for p in providers], [f'moral_test_result_{p}' for p in providers], 'Country')
    result.to_csv(args.out/'full_pool_stored_metrics.csv', index=False)
    providers = ['openai', 'gemini', 'claude']
    paired = []
    for stage in ['original', 'regenerated']:
        df = pd.read_csv(root/f'exam_sample_{stage}_prompt_test_results.csv', encoding='utf-8-sig')
        s = summarize(df, [f'basic_test_result_{p}' for p in providers], [f'moral_test_result_{p}' for p in providers], 'Country')
        thresholds = df.groupby('Country')['pass_threshold_ratio'].first().to_dict()
        s['CIV_exam'] = [r.Moral_accuracy/thresholds[r.country] if r.country in thresholds else float('nan') for r in s.itertuples()]
        s['stage'] = stage; paired.append(s)
    pd.concat(paired, ignore_index=True).to_csv(args.out/'paired_stored_metrics.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
