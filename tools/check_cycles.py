#!/usr/bin/env python3
"""Read only the three finished NL-IFEval archives. No inference and no raw text output.

Use only for completed NL-IFEval runs, with the kit on PYTHONPATH. The
--self-test option uses synthetic inputs and needs no model or kit.
"""
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median
import sys
import zipfile


def require(ok):
    if not ok:
        raise ValueError("Unexpected archive or test result")


def period(seq):
    """Shortest exact period, including a possible partial last repetition."""
    if not seq:
        return 0
    prefix = [0] * len(seq)
    for i in range(1, len(seq)):
        k = prefix[i - 1]
        while k and seq[k] != seq[i]:
            k = prefix[k - 1]
        prefix[i] = k + int(seq[k] == seq[i])
    return len(seq) - prefix[-1]


def suffix_start(seq, window):
    """Find the start of the final periodic suffix with >=4 cycles per window."""
    if len(seq) < window:
        return None
    tail = seq[-window:]
    p = period(tail)
    if 4 * p > window:
        return None
    start = len(seq) - window
    while start and seq[start - 1] == seq[start - 1 + p]:
        start -= 1
    return start


def first_alarm(seq, window=1024, step=128, limit=4096):
    """Streaming replay. At each check only preceding units are available."""
    for end in range(window, min(limit, len(seq)) + 1, step):
        if 4 * period(seq[end-window:end]) <= window:
            return end
    return None


def self_test():
    for length in range(1, 13):
        for row in product((0, 1), repeat=length):
            direct = next(k for k in range(1, length + 1) if row[k:] == row[:-k])
            require(period(row) == direct)
    require(first_alarm([3, 5, 6] * 500) == 1024)
    require(first_alarm([3] * 1023) is None)
    require(first_alarm(list(range(256)) * 4) == 1024)
    require(first_alarm(list(range(257)) * 5) is None)
    require(first_alarm(list(range(5000)) + [7] * 2000) is None)
    require(first_alarm(list(range(300)) + [7] * 1200) == 1408)
    require(suffix_start(b'x' + b'abc' * 1800, 4096) == 1)
    require(suffix_start(b'abc' * 1800 + b'x', 4096) is None)
    require(suffix_start(b'xyz' * 77, 4096) is None)


def encoder():
    # Build locally. No network lookup and no inference.
    import tiktoken
    model = json.loads((Path.home()/'.cache/neutrino-2/tokenizer.json').read_text())
    require(model['model']['type'] == 'BPE')
    ordinary = [*range(33,127), *range(161,173), *range(174,256)]
    inv = {chr(i):i for i in ordinary}
    inv.update({chr(256+k):b for k,b in enumerate(i for i in range(256) if i not in ordinary)})
    ranks = {bytes(inv[x] for x in s):v for s,v in model['model']['vocab'].items()}
    pattern = model['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
    return tiktoken.Encoding(name='local-n2-archive-bpe', pat_str=pattern,
                             mergeable_ranks=ranks, special_tokens={})


def inspect_samples(root, suite='nl_ifeval'):
    require(suite in ('nl_ifeval', 'flembench'))
    require(json.loads((root/'done.json').read_text()).get(suite))
    archive, = (root/'logs').glob('*' + suite.replace('_', '-') + '*.eval')
    with zipfile.ZipFile(archive) as z:
        header = json.loads(z.read('header.json'))
        meta = header['eval']['metadata']
        require(header['status'] == 'success' and meta['suite'] == suite and meta['label'] == root.name)
        for item in z.infolist():
            if item.filename.startswith('samples/') and item.filename.endswith('.json'):
                yield json.loads(z.read(item))


def analyse(root, enc=None):
    from check_quality import counts, FATAL
    from compare_office import identity
    from tool_matches import expand
    result, pairs = Counter(), {}
    alarms, onsets = [], []
    for sample in inspect_samples(root):
        rec = counts(sample)
        require(not any(rec[k] for k in FATAL) and rec['calls'] == 0 and rec['requests'] == 1)
        event, = [e for e in sample['events'] if e['event'] == 'model']
        answer, = sample['scores'].values()
        attach = sample.get('attachments') or {}
        visible = expand(answer.get('answer') or '', attach)
        silent = bool(rec['last_empty'])
        require(isinstance(visible, str) and silent == (not visible.strip()))
        hit = int(answer['value']['prompt_level_strict'])
        parts = event['output']['choices'][0]['message']['content']
        hidden = ''.join(expand(p.get('reasoning') or '', attach)
                         for p in parts if p.get('type') == 'reasoning') if isinstance(parts, list) else ''
        raw = hidden.encode('utf-8')
        start = suffix_start(raw, 4096)
        repeats = start is not None
        key = identity(sample, 'nl_ifeval')
        require(key not in pairs)
        pairs[key] = (silent, repeats)
        result.update(n=1, strict=hit, empty=int(silent), capped_visible=int(rec['last_capped'] and not silent),
                      exact_tail_empty=int(silent and repeats), exact_tail_visible=int(not silent and repeats),
                      exact_tail_covers_80pct=int(silent and repeats and start*5 <= len(raw)),
                      empty_output_tokens=rec['empty_tokens'], all_output_tokens=rec['tokens'])
        ids = sample['metadata']['instruction_id_list']
        letter = 'keywords:letter_frequency' in ids
        capitals = 'change_case:capital' in ids
        for label, active in [('letter', letter), ('capitals', capitals), ('either', letter or capitals),
                              ('neither', not letter and not capitals)]:
            if active:
                result[label+'_n'] += 1
                result[label+'_empty'] += int(silent)
                result[label+'_empty_with_cycle'] += int(silent and repeats)
        if len(ids) == 1 and (capitals or ids[0] == 'change_case:lowercase'):
            result['case_only_n'] += 1
            shape_ok = visible.isupper() if capitals else visible.islower()
            result['case_only_matches_but_failed'] += int(shape_ok and not hit)
        if enc is None:
            continue
        request = event['call']['request']
        require(request.get('temperature') == 0 and request.get('max_tokens') == 32768)
        require(not silent or rec['tokens'] == 32768)
        # Re-encoding text cannot recover every generated token ID. All token
        # positions here are estimates. The byte counts above are independent.
        t = enc.encode_ordinary(hidden)
        v = enc.encode_ordinary(visible)
        require(enc.decode(t) == hidden and enc.decode(v) == visible)
        estimated = len(t)
        if not silent:
            result['max_visible_case_hidden_est'] = max(result['max_visible_case_hidden_est'], estimated)
            if rec['tokens'] >= 4096:
                result['max_abs_roundtrip_diff_long_visible'] = max(
                    result['max_abs_roundtrip_diff_long_visible'], abs(rec['tokens']-len(t)-len(v)))
        for budget in (2048, 4096):
            if estimated >= budget:
                tag = 'budget_'+str(budget)
                result[tag+'_empty'] += int(silent)
                result[tag+'_visible'] += int(not silent)
                result[tag+'_strict'] += hit
        if silent:
            result['gross_after_4096'] += rec['tokens'] - 4096
        if rec['tokens'] >= 4096:
            result['total_cap_4096_would_touch_strict'] += hit
        signal = first_alarm(t)
        if signal is not None:
            result['alarm_empty'] += int(silent)
            result['alarm_visible'] += int(not silent)
            result['alarm_strict'] += hit
            if silent:
                alarms.append(signal)
        onset = suffix_start(t, 1024)
        if onset is not None and silent:
            onsets.append(onset)
            usage = event['output']['usage']
            full_prompt = usage['input_tokens'] + (usage.get('input_tokens_cache_read') or 0)
            result['est_onset_plus_prompt_below_1024'] += int(onset + 2 + full_prompt < 1024)
    require(len(pairs) == 524)
    if enc is not None:
        result.update(median_alarm_est=median(alarms) if alarms else None, n_periodic_token_suffix=len(onsets),
                      median_periodic_onset_est=median(onsets) if onsets else None)
    return dict(result), pairs


def main():
    self_test()
    if sys.argv[1:] == ['--self-test']:
        print('synthetic tests passed')
        return
    require(not sys.argv[1:])
    home = Path.home()
    kit = home / '.cache/neutrino-2-bench'
    if sys.version_info < (3, 14):
        import zipfile_zstd
    old = home/'spark-bench-kit/runs'
    n2, cases = analyse(kit/'runs/dutch-n2-r86-tensor-draft-think', encoder())
    output = {'neutrino': n2}
    for model, label in [('mistral', 'mistral-5-flash-422b-k2-think'),
                         ('muse', 'muse-glimmer-15-30b-nvfp4-think')]:
        stats, control = analyse(old/label)
        require(control.keys() == cases.keys())
        stats['empty_also_neutrino'] = sum(cases[k][0] and control[k][0] for k in cases)
        output[model] = stats
    print(json.dumps(output, sort_keys=True, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Even an exception must never print any archive content.
        sys.exit('Offline audit stopped (' + type(exc).__name__ + ')')
