#!/usr/bin/env python3
"""Load the reviewed YAML experiment and invoke native evaluation entrypoints."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / 'configs/benchmarks/smoke_v1.yaml'


def read_config(path: Path) -> dict[str, Any]:
    source = path.read_text(encoding='utf-8')
    if any(isinstance(event, yaml.AliasEvent) or getattr(event, 'anchor', None)
           for event in yaml.parse(source)):
        raise ValueError('YAML aliases/anchors are unsupported; use explicit leaf catalogs')
    cfg = yaml.safe_load(source)
    if not isinstance(cfg, dict):
        raise ValueError('experiment YAML must be a mapping')
    if 'extends' in cfg:
        raise ValueError('extends is unsupported; catalogs must be direct references')
    return cfg


def resolve_benchmark(path: Path, target: str | None, route: str | None) -> dict[str, Any]:
    entry = read_config(path)
    if entry.get('schema') != 2 or entry.get('scope') not in ('formal', 'smoke'):
        raise ValueError('benchmark requires schema: 2 and formal/smoke scope')
    identities = {'benchmark': {'path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}
    leaves = {}
    for name in ('protocol', 'models', 'services', 'judges'):
        source = (REPO / entry[name]).resolve()
        source.relative_to((REPO / 'configs').resolve())
        leaves[name] = read_config(source)
        if any(isinstance(leaves[name].get(key), str) for key in ('protocol', 'models', 'services', 'judges')):
            raise ValueError('catalogs cannot reference other catalogs')
        identities[name] = {'path': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    for service_name, service in leaves['services'].get('services', {}).items():
        if service.get('stage_config'):
            stage = (REPO / service['stage_config']).resolve()
            stage.relative_to((REPO / 'configs').resolve())
            identities[f'service:{service_name}:stage_config'] = {
                'path': str(stage), 'sha256': hashlib.sha256(stage.read_bytes()).hexdigest()}
    target = target or entry['default_target']
    if target not in leaves['models'] or not re.fullmatch(r'[A-Za-z0-9_.-]+', target):
        raise ValueError('unknown or invalid target')
    model = leaves['models'][target]
    modality = model['modality']
    route = route or ('text_text' if modality == 'text' else 'voice_both')
    modes = {'text_text': ['text'], 'voice_text': ['text'], 'voice_audio': ['audio-text'],
             'voice_both': ['text', 'audio-text']}
    if route not in modes or (modality == 'text') != (route == 'text_text'):
        raise ValueError('target modality does not support the requested route')
    native = copy.deepcopy(leaves['protocol'])
    # Two protocol families: the course protocol (``course.enabled``) and the stage-scaffold
    # protocol of the text evaluation (``arc.stage_scaffold.enabled``: v2_pro client, supervisor
    # review after every session). Course-only model keys do not apply to the latter.
    scaffold = bool(((native.get('arc') or {}).get('stage_scaffold') or {}).get('enabled'))
    if scaffold and (native.get('course') or {}).get('enabled'):
        raise ValueError('a protocol enables either course or arc.stage_scaffold, not both')
    for block in ('counselor', 'speech') if scaffold else ('counselor', 'speech', 'course'):
        native[block] = {**native.get(block, {}), **model.get(block, {})}
    if scaffold:
        for key in ('end_signal', 'think_format', 'directions_to_counselor'):
            native['counselor'].pop(key, None)
    clients = leaves['services']['client']
    hosted_speech = leaves['services'].get('speech', {})
    if modality != 'text':
        native['speech'].update(hosted_speech)
    if model.get('endpoint'):
        native['counselor']['ws_url'] = clients[model['endpoint']]
    native.update(profiles_root=entry['profiles_root'], profile_select=entry['profile_select'],
                  modality=modality, seed=entry['seeds'][0], turn_budget=entry['limits']['turn_budget'])
    max_sessions = entry['limits']['max_sessions']
    if scaffold:
        native['arc']['stage_scaffold']['max_sessions'] = max_sessions
    else:
        native['course']['max_sessions'] = max_sessions
    if native.get('visitor', {}).get('provider') == 'v2pro':
        sources = entry.get('profile_sources') or []
        if len(sources) != 1 or not clients.get('patient_url'):
            raise ValueError('the v2pro client needs one profile source (its cards) and services.client.patient_url')
        native['visitor'].update(cards_file=str((REPO / sources[0]['path']).resolve()),
                                 base_url=clients['patient_url'])
    if entry['scope'] == 'formal' and (native['turn_budget'] != 45 or max_sessions != 12):
        raise ValueError('formal scope requires the complete 45-turn / 12-session protocol')
    if entry['scope'] == 'smoke' and (native['turn_budget'] > 6 or max_sessions > 2):
        raise ValueError('smoke scope cannot exceed 6 turns / 2 sessions')
    runs = (REPO / entry['runs_dir']).resolve()
    runs.relative_to(REPO / 'exp/runs')
    if native['speech'].get('provider') == 'breeze_api':
        cache = (REPO / native['speech'].get('voice_cache_root', str(runs / 'voices'))).resolve()
        cache.relative_to(REPO / 'exp/runs')
        native['speech']['voice_cache_root'] = str(cache)
    data = yaml.safe_dump(native, allow_unicode=True, sort_keys=True).encode()
    destination = runs / 'configurations/effective' / (hashlib.sha256(data).hexdigest() + '.yaml')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        import tempfile
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            stream.write(data)
            temporary = stream.name
        os.replace(temporary, destination)
    cfg = {key: entry[key] for key in ('runtime_timeout_seconds', 'seeds', 'runs_dir', 'generation')}
    cfg.update(schema=1, scope=entry['scope'], arm=target, dynamic_config=str(destination),
               evaluation_modes=modes[route], speech={'tts_url': hosted_speech.get('tts_url') or clients['tts_url'], 'asr_url': hosted_speech.get('stt_url') or clients['asr_url']},
               source_identities=identities, profile_sources=entry.get('profile_sources', []),
               **leaves['judges'])
    return cfg


def phases_for(phase: str, cfg: dict[str, Any]) -> list[str]:
    modes = cfg['evaluation_modes']
    if phase == 'all':
        return ['preflight', 'gen'] + [('judge-text' if mode == 'text' else 'judge-audio') for mode in modes] + ['table']
    if phase == 'judge-text' and 'text' not in modes or phase == 'judge-audio' and 'audio-text' not in modes:
        raise ValueError('requested judge is disabled by evaluation_modes')
    return [phase]


def load_experiment(path: Path, *, target: str | None = None,
                    route: str | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    cfg = resolve_benchmark(path, target, route)
    if cfg.get('schema') != 1:
        raise ValueError('experiment config requires schema: 1')
    def repo_file(value: str) -> str:
        result = (REPO / value).resolve()
        if not result.is_file():
            raise ValueError(f'config file missing: {result}')
        return str(result)
    def label(value: Any) -> str:
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', value) or value in ('.', '..'):
            raise ValueError('generation/pass labels must be safe path components')
        return value
    if type(cfg.get('runtime_timeout_seconds')) is not int or not 0 < cfg['runtime_timeout_seconds'] <= 86400:
        raise ValueError('runtime_timeout_seconds must be in (0, 86400]')
    text, audio, speech = cfg['text_judge'], cfg['audio_judge'], cfg['speech']
    model_env = text['model_env']
    model = os.environ.get(model_env, '')
    if 'text' in cfg.get('evaluation_modes', []) and not model:
        raise ValueError(f'missing text judge model environment variable: {model_env}')
    if text['release'] != 'v1.0/pipeline/text' or audio['release'] != 'v1.0/pipeline/audio-text':
        raise ValueError('this experiment requires the explicit v1.0 pipeline releases')
    seeds = cfg['seeds']
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('seeds must be a nonempty list of nonnegative integers')
    for block in (text, audio):
        if type(block['rps']) not in (int, float) or not 0 < block['rps'] <= 100:
            raise ValueError('judge rps must be in (0, 100]')
    if type(audio['timeout']) is not int or not 0 < audio['timeout'] <= 1800:
        raise ValueError('audio timeout must be in (0, 1800]')
    from omnieval.dynamic.config import load_dynamic_config
    dynamic_path = repo_file(cfg['dynamic_config'])
    native = load_dynamic_config(dynamic_path)
    if native.speech.get('provider') == 'breeze':
        from omnieval.dynamic.providers.speech_breeze import BreezeSpeech
        if any(native.speech.get(k) for k in ('tts_url', 'asr_url')):
            raise ValueError('define local speech endpoints only in the services catalog')
        BreezeSpeech({**native.speech, 'tts_url': speech['tts_url']})
    elif native.speech.get('provider') == 'breeze_api':
        from omnieval.dynamic.registry import build_speech
        build_speech(native)  # constructor validation only; no network
    from urllib.parse import urlsplit
    for url in (speech['asr_url'], text['api_base_url'], audio['api_base_url']):
        parsed = urlsplit(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('service endpoints must be HTTP(S) URLs without credentials/query')
    modes = cfg.get('evaluation_modes')
    if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes) or any(m not in ('text', 'audio-text') for m in modes):
        raise ValueError('evaluation_modes must contain text and/or audio-text')
    if native.modality == 'text' and 'audio-text' in modes:
        raise ValueError('text generation cannot be evaluated as audio')
    if not native.profile_select:
        raise ValueError('select at least one profile in the dynamic config')
    runs = (REPO / cfg['runs_dir']).resolve()
    runs.relative_to(REPO / 'exp/runs')
    for judge in (text, audio):
        if not isinstance(judge.get('passes'), list) or not judge['passes'] or len(set(judge['passes'])) != len(judge['passes']):
            raise ValueError('judge passes must be a nonempty unique list')
        for pass_name in judge['passes']:
            label(pass_name)
    env = {
        'DYNAMIC_CONFIG': dynamic_path,
        'PY': sys.executable, 'SPEECH': native.speech.get('provider', 'noop'), 'ARM': label(cfg['arm']), 'SEEDS': ' '.join(map(str, seeds)),
        'GEN': label(cfg['generation']), 'RUNS_DIR': str(runs),
        'TABLE_OUT': str(runs / 'results'), 'BREEZE_VOICE_CACHE_ROOT': str(runs / 'voices'),
        'BREEZE_TTS_URL': speech['tts_url'], 'QWEN_ASR_URL': speech['asr_url'],
        'PROFILES_ROOT': str((REPO / native.profiles_root).resolve()),
        'PROFILE': native.profile_select[0], 'RT_MODEL': native.counselor['model'],
        'TEXT_JUDGE_MODEL': model, 'QIANFAN': text['api_base_url'],
        'TEXT_EVAL_CONFIG': repo_file(text['config']), 'TEXT_RELEASE': text['release'], 'TEXT_RPS': str(text['rps']),
        'PASSES': ' '.join(label(p) for p in text['passes']),
        'AUDIO_JUDGE_MODEL': audio['model'], 'AIGW': audio['api_base_url'],
        'AUDIO_RELEASE': audio['release'], 'AUDIO_RPS': str(audio['rps']),
        'AUDIO_TIMEOUT': str(audio['timeout']), 'AUDIO_EVAL_CONFIG': repo_file(audio['config']),
    }
    provenance = cfg.get('provenance_environment', {})
    if not isinstance(provenance, dict) or set(provenance) - {'QWEN_TTS_URL'} or any(not isinstance(v, str) for v in provenance.values()):
        raise ValueError('unsupported provenance environment binding')
    env.update(provenance)
    return cfg, env



def validate_profile_source(path: Path, selectors: list[str]) -> None:
    data = json.loads(path.read_text(encoding='utf-8'))
    rows = data.get('personas') if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError('missing evaluation profiles')
    available: set[str] = set()
    for row in rows:
        pid = row.get('profile_id') if isinstance(row, dict) else None
        if not isinstance(pid, str) or not pid or f'mom/{pid}' in available:
            raise ValueError('invalid or duplicate profile ID')
        available.add(f'mom/{pid}')
    if not available.issuperset(selectors):
        raise ValueError('missing selected evaluation profile')


def preflight(cfg: dict[str, Any], env: dict[str, str]) -> None:
    from omnieval.dynamic.config import load_dynamic_config
    from omnieval.dynamic.registry import validate_config
    import httpx
    native = load_dynamic_config(env['DYNAMIC_CONFIG'])
    validate_config(native)
    if not Path(env['PROFILES_ROOT']).is_dir():
        raise ValueError('profiles_root does not exist')
    for source in cfg.get('profile_sources', []):
        path = (REPO / source['path']).resolve()
        validate_profile_source(path, native.profile_select)
    required = {'OPENROUTER_API_KEY', 'BAIDU_API_KEY'}
    if native.counselor['provider'] == 'realtime':
        required.add('OPENAI_API_KEY')
    if 'audio-text' in cfg['evaluation_modes']:
        required.add('BAIDU_EXTERNAL_API_KEY')
    if native.speech.get('provider') == 'breeze_api':
        required.update({native.speech.get('tts_api_key_env', 'BREEZE_API_KEY'),
                         native.speech.get('stt_api_key_env', 'OPENROUTER_API_KEY')})
    supervisor = (native.arc or {}).get('stage_scaffold') or {}
    if supervisor.get('enabled'):
        required.add(supervisor.get('api_key_env') or 'BCE_PINGCE_KEY')
    reviewer = (native.course or {}).get('client_review') or {}
    if reviewer.get('api_key_env'):
        required.add(reviewer['api_key_env'])
    for key in required:
        if not env.get(key):
            raise ValueError(f'missing credential environment variable: {key}')
    if native.visitor.get('provider') == 'v2pro':
        # The simulated client runs on a local model service; fail before any course starts.
        httpx.get(native.visitor['base_url'].rstrip('/') + '/models', timeout=15, trust_env=False).raise_for_status()
    if native.speech.get('provider') == 'breeze':
        for url in [env['BREEZE_TTS_URL'] + '/health', env['QWEN_ASR_URL'] + '/v1/models']:
            httpx.get(url, timeout=15).raise_for_status()
    print('Preflight passed: native configuration, credentials, selected speech services')



def verify_generation(target: Path) -> None:
    """Native CLI can exit zero after a course failure; inspect the actual outcome."""
    try:
        summary = json.loads((target / 'dynamic_summary.json').read_text())
        arcs = summary.get('arcs')
        if summary.get('status') != 'completed' or summary.get('failed') or not isinstance(arcs, list) or not arcs:
            raise ValueError('generation is incomplete or failed')
        failures = {'provider_error', 'state_error', 'degenerate_counselor', 'cost_budget'}
        for arc in arcs:
            if arc.get('arc_outcome') in failures or (arc.get('course') or {}).get('end_reason') in failures:
                raise ValueError('generation contains a failed or unscoreable course')
            sessions = arc.get('sessions')
            if not isinstance(sessions, list) or not sessions:
                raise ValueError('generation has no completed sessions')
            if any(session.get('course_error') or session.get('stop_reason') in failures for session in sessions):
                raise ValueError('generation contains a failed session')
    except (OSError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError('generation summary is missing or invalid') from exc

def run_phase(phase: str, cfg: dict[str, Any], env: dict[str, str]) -> None:
    runs = Path(env['RUNS_DIR'])
    generation = runs / env['GEN']
    support = REPO / 'exp/2026-11-12_v2pro-voice-benchmark'
    timeout = cfg['runtime_timeout_seconds']
    def execute(command: list[str], log: Path) -> None:
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f'{phase}: log={log}', flush=True)
        with log.open('a') as stream:
            subprocess.run(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=timeout, check=True)
    if phase == 'preflight':
        preflight(cfg, env)
    elif phase == 'preview':
        from omnieval.dynamic.config import load_dynamic_config
        native = load_dynamic_config(env['DYNAMIC_CONFIG'])
        if native.speech.get('provider') not in ('breeze', 'breeze_api') or len(native.profile_select) != 1:
            raise ValueError('preview requires Breeze and exactly one profile')
        execute([sys.executable, str(REPO / 'exp/2026-11-12_v2pro-voice-benchmark/preview.py'),
                 '--tts-url', env['BREEZE_TTS_URL'], '--profiles-root', env['PROFILES_ROOT'],
                 '--profile', env['PROFILE'], '--speech-config', env['DYNAMIC_CONFIG'],
                 '--verify-asr', '--out', str(runs / 'preview')], runs / 'preview-phase.log')
    elif phase == 'gen':
        for seed in cfg['seeds']:
            target = generation / f"{env['ARM']}-seed{seed}"
            execute([sys.executable, '-m', 'omnieval.dynamic', '--config', env['DYNAMIC_CONFIG'],
                     '--seed', str(seed), '--run-dir', str(target), '--offline'], target.with_suffix('.log'))
            verify_generation(target)
    elif phase in ('judge-text', 'judge-audio'):
        for seed in cfg['seeds']:
            verify_generation(generation / f"{env['ARM']}-seed{seed}")
        audio = phase == 'judge-audio'
        mode = 'audio-text' if audio else 'text'
        staged = runs / ('data-audio' if audio else 'data-text') / env['GEN']
        execute([sys.executable, str(support / 'prepare_inputs.py'), 'audio' if audio else 'text',
                 str(generation), str(staged)], runs / f'{phase}-prepare.log')
        selected = {f"{env['ARM']}-seed{seed}" for seed in cfg['seeds']}
        arms = sorted(p for p in staged.iterdir() if p.name in selected and p.is_dir() and any(p.glob('visitor-*/session_*/record_generated.txt')))
        if not arms:
            raise ValueError('no completed, scoreable sessions found')
        for pass_name in cfg['audio_judge' if audio else 'text_judge']['passes']:
            for arm in arms:
                out = runs / 'judge-qianfan-v1.0' / env['GEN'] / mode / pass_name / arm.name
                prefix = 'AUDIO' if audio else 'TEXT'
                command = [sys.executable, '-m', 'omnieval', '--config', env[prefix + '_EVAL_CONFIG'],
                           '--evaluation-release', env[prefix + '_RELEASE'], '--data-root', str(arm),
                           '--api-model', env[prefix + '_JUDGE_MODEL'], '--api-base-url', env['AIGW' if audio else 'QIANFAN'],
                           '--run-dir', str(out), '--rps', env[prefix + '_RPS']]
                if audio:
                    command += ['--timeout', env['AUDIO_TIMEOUT']]
                execute(command, out.parent.parent / 'logs' / f'{pass_name}_{arm.name}.log')
    elif phase == 'table':
        execute([sys.executable, str(support / 'build_table.py'), '--gen-root', str(generation),
                 '--judge-root', str(runs / 'judge-qianfan-v1.0' / env['GEN']), '--out', env['TABLE_OUT']], runs / 'table.log')
    else:
        raise ValueError(f'unknown phase: {phase}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['check', 'preview', 'preflight', 'gen', 'judge-text', 'judge-audio', 'table', 'all'], nargs='?', default='check')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--target', help='Counselor model ID from the models catalog')
    parser.add_argument('--route', choices=['text_text', 'voice_text', 'voice_audio', 'voice_both'])
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(REPO / '.env', override=False)
    cfg, settings = load_experiment(args.config, target=args.target, route=args.route)
    if args.phase == 'check':
        print(f'Config valid: {args.config.resolve()}')
        return 0
    identities = dict(cfg['source_identities'])
    for name, source in [('dynamic', Path(settings['DYNAMIC_CONFIG'])),
                         ('text_judge', Path(settings['TEXT_EVAL_CONFIG'])),
                         ('audio_judge', Path(settings['AUDIO_EVAL_CONFIG']))]:
        identities[name] = {'path': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    # Hash the resolved mapping too, so edits to catalogs cannot hide behind the same benchmark entrypoint.
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    identities['experiment'] = {'path': str(args.config.resolve()), 'resolved_sha256': digest}
    manifest_dir = Path(settings['RUNS_DIR']) / 'configurations' / digest
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / 'manifest.json').write_text(json.dumps(identities, indent=2), encoding='utf-8')
    env = {**os.environ, **settings}
    # Native preflight resolves named credentials from the current process.
    os.environ.update(settings)
    for phase in phases_for(args.phase, cfg):
        run_phase(phase, cfg, env)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
