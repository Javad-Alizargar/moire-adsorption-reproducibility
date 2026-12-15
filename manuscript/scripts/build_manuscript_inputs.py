"""Build LaTeX result macros, tables and citations from audited project records."""

import json
import re
import unicodedata
from pathlib import Path


MANUSCRIPT = Path(__file__).resolve().parents[1]
PROJECT = MANUSCRIPT.parent


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def number(value, digits):
    return f'{value:.{digits}f}'


def bounds(values, digits):
    return f'{number(min(values), digits)}--{number(max(values), digits)}'


def exponent(value, digits=2):
    coefficient, power = f'{value:.{digits}e}'.split('e')
    return f'${coefficient}\\times10^{{{int(power)}}}$'


def write_numbers():
    simulation = load(PROJECT / 'results' / 'adsorption_inverse_benchmark.json')
    replay = load(PROJECT / 'data' / 'upstream' / 'cambridge-55076' / 'water_kinetics_replay.json')
    summary = simulation['summary']
    fields = {'MeanDifference': exponent(simulation['checks']['noiseless_uniform_exchange_mean_max_difference'])}
    fields['TraceDiscrepancy'] = exponent(max(x['unscaled_max_trace_error_grid_12_24_48'][1]
                                              for x in simulation['checks'].values() if isinstance(x, dict)))
    fields['MeanErrors'] = bounds([100 * x['median_absolute_relative_D_error'] for x in summary
                                   if x['design'] == 'mean' and x['median_absolute_relative_D_error'] is not None], 1) + r'\%'
    fields['ForecastErrors'] = bounds([100 * x['median_heldout_local_rmse'] for x in summary if x['design'] == 'mixed'], 4)
    labels = ('Uniform', 'Weak', 'Strong')
    repeats = simulation['design']['random_replicates']
    fields['NoiseReplicates'] = str(repeats)
    table = []
    for width, key in ((0.1, 'NarrowErrors'), (0.2, 'MediumErrors'), (0.35, 'WideErrors')):
        selected = [row for row in summary if row['design'] == 'mixed' and row['blur'] == width]
        errors = bounds([100 * x['median_absolute_relative_D_error'] for x in selected], 1)
        fields[key] = errors + r'\%'
        assert len(selected) == len(labels)
        if table:
            table.append(r'\addlinespace')
        for case_index, (row, label) in enumerate(zip(selected, labels)):
            footprint = f'{width:.2f}' if case_index == 0 else ''
            median = 100 * row['median_absolute_relative_D_error']
            low, high = [100 * value for value in row['absolute_relative_D_error_iqr']]
            forecast = 100 * row['median_heldout_local_rmse']
            hits = row['D_search_bound_hits']
            fraction = 100 * row['D_search_bound_hit_fraction']
            table.append(f'{footprint} & {label} & {median:.1f} [{low:.1f}, {high:.1f}] & {forecast:.4f} '
                         f'& {hits}/{repeats} ({fraction:.1f}\\%)' + r' \\')
    stress = {x['second_exchange_harmonic']: x for x in simulation['exchange_shape_discrepancy']}
    for key, perturbation in [('MismatchNegative', -0.12), ('MismatchZero', 0.0), ('MismatchPositive', 0.12)]:
        signed = 100 * stress[perturbation]['median_signed_relative_D_error']
        fields[key] = f'{signed:+.1f}' + r'\%'
    fields['MismatchForecast'] = bounds([100 * x['median_heldout_local_rmse'] for x in stress.values()], 4)
    for key, item in zip(['EnergyOne', 'EnergyTwo', 'UnleveledOne', 'UnleveledTwo'], replay['arrhenius']):
        fields[key] = number(item['arrhenius_regressions'][0]['Ea_meV'], 2)
    fields['ReplayRange'] = bounds([r['Ea_meV'] for g in replay['arrhenius'] for r in g['arrhenius_regressions']], 2)
    fields['DosingCount'] = f"{sum(x['number_of_points'] for x in replay['uptake']):,}"
    (MANUSCRIPT / 'result_macros.tex').write_text('\n'.join('\\newcommand{\\' + k + '}{' + v + '}'
                                                           for k, v in fields.items()) + '\n', encoding='utf-8')
    synthetic_header = (r'$\sigma/L$ & Case & \shortstack{Absolute relative $D$ error (\%)\\Median [Q1, Q3]} & '
                        r'\shortstack{Forecast RMSE (pp)\\Median} & \shortstack{Near a bound\\Count (fraction)} \\')
    (MANUSCRIPT / 'synthetic_table.tex').write_text('\n'.join([
        r'\small', r'\begin{tabular}{@{}clccc@{}}', r'\toprule', synthetic_header, r'\midrule',
        *table, r'\bottomrule', r'\end{tabular}', '']), encoding='utf-8')
    replay_rows = []
    for leveling, low, high in [('Leveled', 0, 1), ('Unleveled', 2, 3)]:
        for weight, label in [(0, 'Inverse half-width'), (1, 'Inverse propagated log-variance')]:
            pair = [number(replay['arrhenius'][j]['arrhenius_regressions'][weight]['Ea_meV'], 2) for j in (low, high)]
            replay_rows.append(f'{leveling} & {label} & {pair[0]} & {pair[1]}' + r' \\')
    replay_header = r'Tail treatment & Weighting & $0.22\,\text{\AA}^{-1}$ & $0.55\,\text{\AA}^{-1}$ \\'
    (MANUSCRIPT / 'replay_table.tex').write_text('\n'.join([
        r'\begin{tabular}{lccc}', r'\toprule', replay_header, r'\midrule',
        *replay_rows, r'\bottomrule', r'\end{tabular}', '']), encoding='utf-8')


SUPPLEMENTARY_RECORDS = [
    dict(key='langmuir1918', authors=['Langmuir, Irving'],
         title='The adsorption of gases on plane surfaces of glass, mica and platinum',
         journal='Journal of the American Chemical Society', volume='40', pages='1361–1403', year=1918,
         doi='10.1021/ja02242a004'),
    dict(key='tamtogl2015', authors=['Tamtögl, Anton', 'Bahn, Emanuel', 'Zhu, Jianding', 'Fouquet, Peter',
                                 'Ellis, John', 'Allison, William'],
         title='Graphene on Ni(111): Electronic Corrugation and Dynamics from Helium Atom Scattering',
         journal='The Journal of Physical Chemistry C', volume='119', pages='25983–25990', year=2015,
         doi='10.1021/acs.jpcc.5b08284'),
    dict(key='tamtoglcorrection2021', authors=['Tamtögl, Anton', 'Bahn, Emanuel', 'Sacchi, Marco', 'Zhu, Jianding',
                                           'Ward, David J.', 'Jardine, Andrew P.', 'Jenkins, Stephen J.',
                                           'Fouquet, Peter', 'Ellis, John', 'Allison, William'],
         title='Author Correction: Motion of water monomers reveals a kinetic barrier to ice nucleation on graphene',
         journal='Nature Communications', volume='12', pages='6828', year=2021,
         doi='10.1038/s41467-021-27211-w'),
]


def flatten_tex(path):
    text = path.read_text(encoding='utf-8')
    def substitute(match):
        nested = MANUSCRIPT / match[1]
        if nested.name == 'references.tex':
            return ''
        return flatten_tex(nested)
    return re.sub(r'\\input\{([^}]+)\}', substitute, text)


def escape(text):
    replacements = {'&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '–': '--', '—': '---',
                    '‐': '-', '−': '-', '₂': r'$_2$', '₃': r'$_3$', '₄': r'$_4$'}
    accents = {'\u0301': "\\'", '\u0308': '\\"', '\u0303': '\\~', '\u030a': r'\r',
               '\u0327': r'\c', '\u030c': r'\v', '\u0306': r'\u'}
    output = []
    for character in text:
        parts = unicodedata.normalize('NFD', character)
        if len(parts) == 2 and parts[1] in accents:
            base = r'\i' if parts[0] == 'i' else parts[0]
            output.append(accents[parts[1]] + '{' + base + '}')
        else:
            output.append(replacements.get(character, character))
    return ''.join(output)


def format_names(authors):
    names = []
    for author in authors:
        surname, _, given = author.partition(', ')
        if given:
            name = f'{given} {surname}'
        else:
            name = surname
        names.append(escape(name))
    return ', '.join(names)


def write_references():
    ledger = load(PROJECT / 'literature' / 'reference_evidence.json')
    records = {item['key']: item for item in ledger + SUPPLEMENTARY_RECORDS}
    text = flatten_tex(MANUSCRIPT / 'manuscript.tex')
    citations = list(dict.fromkeys(key.strip() for match in re.findall(r'\\cite\{([^}]+)\}', text)
                                   for key in match.split(',')))
    assert set(citations) <= records.keys(), set(citations) - records.keys()
    entries = []
    for key in citations:
        item = records[key]
        names = format_names(item['authors'])
        title = escape(item['title'])
        journal = escape(item['journal'])
        volume = f" \\textbf{{{escape(item['volume'])}}}" if item['volume'] else ''
        page = f", {escape(item['pages'])}" if item['pages'] else ''
        publication = f"{journal}{volume}{page} ({item['year']})"
        if item['doi']:
            publication += r'. \doiref{' + item['doi'] + '}'
        else:
            publication = r'\href{' + item['url'] + '}{' + publication + '}'
        entries.append(f"\\bibitem{{{key}}}\n{names}. {title}. {publication}.\n")
    path = MANUSCRIPT / 'references.tex'
    path.write_text('\\begin{thebibliography}{99}\n' + '\n'.join(entries) + '\\end{thebibliography}\n', encoding='utf-8')
    return len(entries)


if __name__ == '__main__':
    write_numbers()
    print(f'Generated result macros, two tables and {write_references()} cited references.')
