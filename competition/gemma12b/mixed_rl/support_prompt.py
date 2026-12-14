"""Versioned agent tool instructions for τ² support rollouts and evaluation."""

import hashlib
from pathlib import Path

TELECOM_ROLE_GUIDANCE_V2 = "v2"
SUPPORT_ROLE_GUIDANCE_VERSIONS = ("v3", "v4", "v5", "v6")
SUPPORT_ROLE_GUIDANCE_VERSION = SUPPORT_ROLE_GUIDANCE_VERSIONS[-1]
SUPPORT_DOMAINS = ("airline", "retail", "telecom")

TELECOM_TOOL_ROLE_GUIDANCE = (
    "Call only functions listed in your provided tools. The customer performs phone checks and device changes "
    "described as user actions in the manual. Never call customer-only tools yourself, even if the manual names "
    "them. Ask the customer in plain language to perform the action and wait for their reply. If a function is "
    "unavailable to you, do not retry the call."
)

_TOOL_ALLOWLIST = (
    "# Tool ownership and error recovery\n"
    "Before every tool call, check the exact function name against your agent tool list: {tool_names}. "
    "Never call a function outside this list. A function mentioned in the manual does not grant you access to it.\n"
)
_LEGACY_TOOL_NOT_FOUND = "If a tool returns 'not found', stop calling that function, including with different arguments. "
_TOOL_ERROR_RECOVERY = (
    "If the tool itself is unavailable or unrecognized, do not call it again. "
    "If an available tool cannot find a record, verify the identifier with the customer or an available lookup tool "
    "before retrying with corrected arguments. "
)
_TELECOM_TOOL_OWNERSHIP = (
    "When a step requires a phone check or change you cannot call, ask the customer to do that one step in plain "
    "language. Wait for their reply before moving to the next dependent step.\n"
    "{error_recovery}"
    "For a phone action, ask the customer to perform it. For other actions, explain the limitation or use an "
    "available agent tool.\n"
    "Report a check or change as completed only after a successful tool response or explicit confirmation from "
    "the customer."
)
_ACCOUNT_TOOL_OWNERSHIP = (
    "The customer provides information and decisions in chat. Ask for any details or explicit approval required "
    "by the policy, and wait for the reply before taking the affected account action.\n"
    "{error_recovery}"
    "Explain the limitation or use an available agent tool.\n"
    "Treat the customer's approval as permission to proceed. Report an account check or change as completed "
    "only after a successful tool response."
)
_NEW_BOOKING_PAYMENTS = (
    "Only when calling `book_reservation` for a new booking the customer has explicitly confirmed, "
    "format each `payment_methods` entry with `payment_id` instead of `id`. "
    "Use the selected method's key in the `payment_methods` map from `get_user_details` as `payment_id`. "
    "Set `amount` to the amount charged to that method in dollars. "
    "Split payments must sum to the booking total including fees."
)

_TELECOM_MANUAL_REVISIONS = (
    (
        "Here are the actions a user is able to take on their device.",
        "Only the customer can perform the phone diagnostics and changes listed below. "
        "Describe one action in plain language and wait for the customer to report the result.",
    ),
    (
        "`check_status_bar()` can be used to check if the user is facing a service issue.",
        "Ask the customer to look at the phone's status bar and tell you which service icons are visible.",
    ),
    (
        "You can check if Airplane Mode is ON by using `check_status_bar()` or `check_network_status()`.",
        "Ask the customer to check whether Airplane Mode is on and tell you what they see.",
    ),
    (
        "Use `check_sim_status()` to check the status of the SIM card.",
        "Ask the customer to check the SIM status on their phone and report what it shows.",
    ),
    (
        "`run_speed_test()` can be used to check for potential issues with mobile data.",
        "Ask the customer to run a speed test on their phone and report the result.",
    ),
    (
        "If `check_network_status()` shows mobile data is disabled, guide the user to use `toggle_data()` "
        "to turn mobile data ON.",
        "Ask the customer whether mobile data is enabled. If the customer confirms it is off, "
        "ask them to turn it on.",
    ),
    (
        "`can_send_mms()` tool on the user's phone can be used to check if the user is facing an MMS issue.",
        "Ask the customer whether the messaging app on their phone can send MMS and wait for their answer.",
    ),
    (
        'If `check_network_status()` shows "2G", guide the user to use `set_network_mode_preference(mode: str)` '
        "to switch to a network mode that includes 3G, 4G, or 5G "
        '(e.g., `"4g_5g_preferred"` or `"4g_only"`).',
        "Ask the customer what network type their phone displays. If they report 2G, "
        "guide them to choose a mode that supports 3G, 4G, or 5G, such as 4G or 5G preferred.",
    ),
)

_TELECOM_PAYMENT_INSTRUCTIONS = (
    "- Inform the user that a payment request has been sent. They should:\n"
    "    - Check their payment requests using the check_payment_request tool.\n"
    "- If the user accepts the payment request, use the make_payment tool to make the payment."
)
_TELECOM_CUSTOMER_PAYMENT = (
    "- Tell the customer you sent a payment request. Ask them to open it and complete the payment themselves "
    "if they choose to accept it. Wait for their reply."
)


def guidance_identity(version=SUPPORT_ROLE_GUIDANCE_VERSION):
    """Bind evaluation results to the shared support prompt implementation."""
    return {
        "version": version,
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _guided_policy(policy, tools, ownership, guidance):
    tool_names = ", ".join(tool.name for tool in tools)
    error_recovery = _TOOL_ERROR_RECOVERY if guidance in ("v5", "v6") else _LEGACY_TOOL_NOT_FOUND
    rules = _TOOL_ALLOWLIST.format(tool_names=tool_names) + ownership.format(error_recovery=error_recovery)
    return policy + "\n\n" + rules


def telecom_agent_policy(policy, tools, guidance):
    """Render the selected guidance, including the original wording for saved true receipts."""
    if guidance is False:
        return policy
    if guidance is True:
        return TELECOM_TOOL_ROLE_GUIDANCE + "\n\n" + policy
    if guidance in ("v4", "v5", "v6"):
        for original, revised in _TELECOM_MANUAL_REVISIONS:
            policy = policy.replace(original, revised)
    if guidance in ("v5", "v6"):
        policy = policy.replace(_TELECOM_PAYMENT_INSTRUCTIONS, _TELECOM_CUSTOMER_PAYMENT)
    if guidance == TELECOM_ROLE_GUIDANCE_V2 or guidance in SUPPORT_ROLE_GUIDANCE_VERSIONS:
        return _guided_policy(policy, tools, _TELECOM_TOOL_OWNERSHIP, guidance)
    raise ValueError(f"Unknown telecom role guidance {guidance!r}")


def support_agent_policy(policy, tools, domain, guidance):
    """Render agent-only rules using the environment's tool roster and the saved prompt version."""
    if domain not in SUPPORT_DOMAINS:
        raise ValueError(f"Unknown τ² support domain {domain!r}")
    if domain == "telecom":
        return telecom_agent_policy(policy, tools, guidance)
    if guidance in SUPPORT_ROLE_GUIDANCE_VERSIONS:
        rules = _ACCOUNT_TOOL_OWNERSHIP
        tools = tuple(tools)
        if domain == "airline" and guidance == "v6" and any(tool.name == "book_reservation" for tool in tools):
            rules += "\n" + _NEW_BOOKING_PAYMENTS
        return _guided_policy(policy, tools, rules, guidance)
    if guidance is False:
        return policy
    raise ValueError(f"Unknown {domain} role guidance {guidance!r}")


def guidance_evidence(guidance):
    """Record the protocol that produced an episode or its failure receipt."""
    if guidance in SUPPORT_ROLE_GUIDANCE_VERSIONS:
        return {"support_role_guidance": guidance}
    if guidance:
        return {"telecom_role_guidance": guidance}
    return {}
