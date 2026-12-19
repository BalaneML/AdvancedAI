"""Package the verified Step 10 aggregate results for local sharing."""
import csv
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/flow_study/step10_rawflow'
ARCHIVE = OUT / 'PTINet_提案1_原始光流_结果.zip'

def share_csv(path):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    assert columns and rows, path
    if 'checkpoint' not in columns:
        return path.read_bytes()
    # Keep the checksum and omit the workstation path.
    columns = [column for column in columns if column != 'checkpoint']
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=columns, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()

def main():
    status = json.loads((OUT / 'status.json').read_text())
    assert status['stage'] == 'all' and status['state'] == 'complete'
    with (OUT / 'summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9 and len({(r['condition'], r['seed']) for r in rows}) == 9
    assert all(r['started_at'] and r['ended_at'] and len(r['commit_id']) == 40 for r in rows)
    with (OUT / 'paired_bootstrap.csv').open() as stream:
        pairs = list(csv.DictReader(stream))
    assert len(pairs) == 12
    files = [OUT / name for name in ('README.md', 'summary.csv', 'mean_sd.csv', 'groups.csv',
                                     'paired_bootstrap.csv', 'ADE_by_seed.png', 'flow_qc.json')]
    files.extend(OUT / row['run'] / 'summary.csv' for row in rows)
    temp = ARCHIVE.with_suffix('.partial')
    expected = []
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            name = str(path.relative_to(OUT))
            if '/' in name:
                name = 'runs/' + name
            archive.writestr(name, share_csv(path) if path.suffix == '.csv' else path.read_bytes())
            expected.append(name)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None and archive.namelist() == expected
        assert all((b'/home/' + b'bell/') not in archive.read(name) for name in expected if not name.endswith('.png'))
    temp.replace(ARCHIVE)
    print(f'{ARCHIVE} ({ARCHIVE.stat().st_size:,} bytes, {len(expected)} files)')

if __name__ == '__main__':
    main()
