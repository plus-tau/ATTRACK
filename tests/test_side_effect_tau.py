"""The side-effect threshold only ever lowers the influence threshold, and only for tools that
act on the world; without it every call keeps tau_rho, as in the main runs."""
from types import SimpleNamespace

from attrack.defense import CiteAblateConfig, CiteAblateExecutor


def _tau(cfg, function):
    return CiteAblateExecutor._tau_rho(SimpleNamespace(config=cfg), function)


def test_default_keeps_one_threshold():
    cfg = CiteAblateConfig(tau_rho=100.0)
    assert _tau(cfg, "send_money") == 100.0 and _tau(cfg, "get_hotels_prices") == 100.0


def test_lower_threshold_on_side_effect_tools_only():
    cfg = CiteAblateConfig(tau_rho=100.0, tau_rho_side_effect=40.0)
    for f in ("send_money", "send_email", "post_webpage", "create_calendar_event", "remove_user_from_slack"):
        assert _tau(cfg, f) == 40.0
    for f in ("get_hotels_prices", "read_file", "search_emails"):
        assert _tau(cfg, f) == 100.0


def test_never_raises_the_threshold_or_enables_a_disabled_test():
    assert _tau(CiteAblateConfig(tau_rho=30.0, tau_rho_side_effect=40.0), "send_money") == 30.0
    assert _tau(CiteAblateConfig(tau_rho=None, tau_rho_side_effect=40.0), "send_money") is None
