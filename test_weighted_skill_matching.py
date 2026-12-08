from utils import calculate_weighted_skill_coverage


def test_required_skills_count_more_than_preferred():
    result = calculate_weighted_skill_coverage(
        matched_required=["Python"], missing_required=["SQL"],
        matched_preferred=["Docker"], missing_preferred=["Kubernetes"]
    )
    # 3 earned + 1 earned, out of 8 possible = 50%.
    assert result["weighted_skill_coverage"] == 50.0
    assert result["required_skill_coverage"] == 50.0
    assert result["preferred_skill_coverage"] == 50.0
    assert result["missing_critical_skills"] == ["SQL"]


def test_required_only_profile_is_supported():
    result = calculate_weighted_skill_coverage(["Python"], ["SQL"])
    assert result["weighted_skill_coverage"] == 50.0
    assert result["preferred_skill_coverage"] is None
    assert result["possible_points"] == 6


def test_empty_profile_returns_none_not_zero():
    result = calculate_weighted_skill_coverage([], [])
    assert result["weighted_skill_coverage"] is None
    assert result["possible_points"] == 0


def test_required_category_wins_duplicate():
    result = calculate_weighted_skill_coverage(
        ["Python"], [], ["python", "Docker"], []
    )
    assert result["matched_preferred_count"] == 1
    assert result["possible_points"] == 4
