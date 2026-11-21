"""Create a tool session for the 500-scene evaluation split."""
from copy import deepcopy
from mida import protocol_ids
from mida.tools import runtime as base
from mida.tools.case_session import AuxiliaryTestSession, AuxiliaryAPSession
from mida.tools.english import EnglishSession
from mida.tools.surface_water import TemporalSession

VERSION = "assessment_evaluation"
# Compatibility with the version identifier in existing runtime bundles.
SUPPORTED_SUITE_VERSIONS = (VERSION, protocol_ids.EVALUATION_SUITE, protocol_ids.EVALUATION_SUITE_ALIAS)
SCENE_COUNT = 500


class EvaluationTestSession(AuxiliaryTestSession):
    def __init__(self, config, output_dir=None):
        base.require(config.get('suite_version') in SUPPORTED_SUITE_VERSIONS
                     and config.get('suite_split') == 'TEST_AUX_B', 'frozen_TEST500_suite_required')
        base.require(len(config['allowed_case_ids']) == SCENE_COUNT, 'frozen_500_roster_required')
        temporary = deepcopy(config)
        temporary['suite_version'] = protocol_ids.AUXILIARY_SUITE
        super().__init__(temporary, output_dir)
        base.require(self.suite_identity['original_episode_id'] == config['original_episode_id'],
                     'evaluation_original_identity_mismatch')
        self.config = deepcopy(config)
        self._config_sha = base.digest(config)


class EvaluationAPSession(AuxiliaryAPSession):
    def __init__(self, backend):
        base.require(isinstance(backend, EvaluationTestSession), 'evaluation_backend_required')
        backend.validate_suite_again()
        self.backend = backend
        self._assets_sha = base.digest(backend.assets)
        self._attempts = set()
        self.journal = []


def runtime_session(config, output):
    backend = EvaluationTestSession(config, output)
    return TemporalSession(EnglishSession(EvaluationAPSession(backend)), config, output)
