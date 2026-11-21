"""Validate language at the tool and executor boundaries."""
from copy import deepcopy
import re

from mida.tools import session as boundary
from mida.agent.tool_schema import NativeToolProtocolError
from mida.tools.runtime import canonical, digest

catalog = boundary.catalog
function_catalog = boundary.function_catalog
# Includes rare Han extensions, compatibility ideographs and Chinese punctuation.
CHINESE = re.compile(r'[\u2e80-\u2fff\u3000-\u303f\u3100-\u312f\u31a0-\u31bf'
                     r'\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\ufe30-\ufe4f'
                     r'\uff01-\uff60\U00020000-\U000323af]')
BASIC_CHINESE = re.compile(r'[\u3400-\u9fff\uf900-\ufaff]')
ESCAPED_UNICODE = re.compile(r'\\u([0-9a-fA-F]{4})')


class LanguageContractError(ValueError):
    pass


def contains_Chinese(text):
    # Escaping Chinese into ASCII is not a translation. Also reject escaped
    # occurrences inside strings that are not standalone JSON objects.
    decoded = ESCAPED_UNICODE.sub(lambda m: chr(int(m.group(1), 16)), text)
    decoded = decoded.encode('utf-16-le', errors='surrogatepass').decode('utf-16-le', errors='surrogatepass')
    return bool(CHINESE.search(text) or CHINESE.search(decoded))


def assert_English_payload(value):
    if isinstance(value, str):
        if contains_Chinese(value):
            raise LanguageContractError('English_only_payload_required')
    elif isinstance(value, dict):
        for k, v in value.items():
            assert_English_payload(k)
            assert_English_payload(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            assert_English_payload(item)


def standing_mission():
    from mida.agent.prompts import standing_mission as load_mission

    mission = load_mission()
    if not mission or BASIC_CHINESE.search(mission):
        raise ValueError('English_standing_mission_required')
    return mission


def normalize_syntax(raw, tools, protocol='qwen35_native'):
    try:
        # Catch Chinese in raw reasoning, argument JSON or otherwise discarded
        # control prefixes too, not only the final normalized prose.
        for key in ('text', 'message'):
            if key in raw:
                assert_English_payload(raw[key])
        decision = boundary.normalize_syntax(raw, tools, protocol)
        prose = decision.get('text', '')
        if not isinstance(prose, str) or BASIC_CHINESE.search(prose):
            raise NativeToolProtocolError(
                'output_language_violation',
                'Assistant prose must be English. Raw output is preserved; no retry or translation.',
                raw=raw,
            ) from ValueError('non_English_assistant_prose')
        assert_English_payload(decision)
    except LanguageContractError as exc:
        raise NativeToolProtocolError('output_language_violation',
            'English-only output required, including arguments. Raw output retained offline; no retry or translation.', raw=raw) from exc
    return decision


class EnglishSession:
    """Outermost MCP boundary: detail and failure responses included."""
    def __init__(self, session):
        self.session = session

    def tools(self):
        tools = self.session.tools()
        assert_English_payload(tools)
        return tools

    def dispatch(self, name, arguments):
        assert_English_payload(name)
        assert_English_payload(arguments)
        original = self.session.dispatch(name, deepcopy(arguments))
        response_sha = digest(original)
        try:
            assert_English_payload(original)
        except LanguageContractError:
            self._log({'status': 'language_contract_violation', 'source_sha256': response_sha})
            raise
        self._log({'status': 'ok', 'tool': name, 'arguments': arguments,
                   'source_sha256': response_sha, 'English_response_sha256': response_sha,
                   'model_response': original})
        return deepcopy(original)

    def _log(self, record):
        output = getattr(self.session, 'output', None)
        if output is not None:
            with (output / 'ENGLISH_CALLS.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(canonical(record) + '\n')
