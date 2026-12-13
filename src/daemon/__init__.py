"""
ASH daemon: the always-on runtime.

    AmbientRuntime  -- the 24h loop (poll -> journal -> attend -> observe/respond)
    AttentionGate   -- observe vs respond; direct address always wins
    Journal         -- raw event log + deterministic rollup into episodic memory
    PrivacyPolicy   -- pause, redaction, retention, local-only
    service         -- config, single instance, signals, control socket, watchdog
"""

from .companion.attention import AttentionGate, Disposition, AttentionDecision
from .memory.journal import Journal
from .privacy import PrivacyPolicy
from .ambient import AmbientRuntime, AmbientConfig
from .memory.wondering import Wonderer, Knowledge, WonderingConfig, Environment
from .companion.social import SocialLearner, ReactionTracker, FlowDetector
from .service import (
    load_config, DEFAULT_CONFIG, SingleInstance, ControlServer,
    control_client, setup_logging, Watchdog, install_signal_handlers, Stopper,
    load_or_create_control_token,
)
from .nlu import yesno

__all__ = [
    "AttentionGate", "Disposition", "AttentionDecision", "Journal",
    "PrivacyPolicy", "AmbientRuntime", "AmbientConfig", "load_config",
    "Wonderer", "Knowledge", "WonderingConfig", "Environment", "SocialLearner", "ReactionTracker", "FlowDetector",
    "DEFAULT_CONFIG", "SingleInstance", "ControlServer", "control_client",
    "setup_logging", "Watchdog", "install_signal_handlers", "Stopper", "load_or_create_control_token","yesno"
]
