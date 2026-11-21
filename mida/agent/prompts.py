"""Shared standing mission, task list, and tool catalog."""
from mida.paths import ROOT


def standing_mission():
    return (ROOT / 'prompts/standing_mission.txt').read_text(encoding='utf-8').strip()


def tool_catalog():
    from mida.agent.assessment_input import function_catalog
    return function_catalog()


TASKS = (
    'building_damage_assessment', 'landslide_extent_assessment',
    'landslide_change_assessment', 'flood_extent_assessment',
    'road_impact_assessment', 'road_blockage_assessment',
)
