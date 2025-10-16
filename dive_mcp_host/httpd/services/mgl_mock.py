"""Mock MGL (Model Governance Layer) package.

This is a mock implementation of the MGL package for rule governance.
It can be easily swapped out with the real MGL package when available.
"""

import time
from typing import Any


class GovernanceResult:
    """Result from governance analysis.

    Attributes:
        prompt: Enhanced prompt with rule analysis.
        rules: List of rules extracted from user input.
        conflicts: List of detected conflicts with existing rules.
    """

    def __init__(
        self,
        prompt: str,
        rules: list[dict[str, Any]],
        conflicts: list[str],
    ) -> None:
        """Initialize governance result.

        Args:
            prompt: Enhanced prompt with rule details.
            rules: List of rules extracted from user input.
            conflicts: List of conflict descriptions.
        """
        self.prompt = prompt
        self.rules = rules
        self.conflicts = conflicts

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization.

        Returns:
            Dictionary representation of governance result.
        """
        return {
            "prompt": self.prompt,
            "rules": self.rules,
            "conflicts": self.conflicts,
        }


class MGL:
    """Mock Model Governance Layer for rule management.

    This is a placeholder implementation that will be replaced
    with the actual MGL package when it becomes available.

    The mock stores temporary rules in memory using class-level storage.
    """

    # Class-level storage for temporary rules (in-memory)
    # Key: role name, Value: list of rule dictionaries
    _temp_rules: dict[str, list[dict[str, Any]]] = {}

    # Class-level storage for committed rules (simulates persistent storage)
    # Pre-populated with some example rules for testing
    _committed_rules: dict[str, list[dict[str, Any]]] = {
        "Teacher": [
            {
                "id": "rule_teacher_1",
                "description": "Teachers must provide feedback on student assignments within 3 business days",
                "role": "Teacher",
                "type": "governance",
                "is_temporary_rule": False,
            },
            {
                "id": "rule_teacher_2",
                "description": "Teachers can access student academic records and learning analytics",
                "role": "Teacher",
                "type": "governance",
                "is_temporary_rule": False,
            },
            {
                "id": "rule_teacher_3",
                "description": "Teachers must maintain professional communication standards in all interactions",
                "role": "Teacher",
                "type": "governance",
                "is_temporary_rule": False,
            },
        ],
        "Student": [
            {
                "id": "rule_student_1",
                "description": "Students can view their own grades and assignment feedback",
                "role": "Student",
                "type": "governance",
                "is_temporary_rule": False,
            },
            {
                "id": "rule_student_2",
                "description": "Students must submit assignments by the specified deadline to receive full credit",
                "role": "Student",
                "type": "governance",
                "is_temporary_rule": False,
            },
        ],
        "Administrator": [
            {
                "id": "rule_admin_1",
                "description": "Administrators have full access to user management and system configuration",
                "role": "Administrator",
                "type": "governance",
                "is_temporary_rule": False,
            },
            {
                "id": "rule_admin_2",
                "description": "Administrators must conduct security audits quarterly",
                "role": "Administrator",
                "type": "governance",
                "is_temporary_rule": False,
            },
            {
                "id": "rule_admin_3",
                "description": "Administrators can override role permissions in emergency situations with proper documentation",
                "role": "Administrator",
                "type": "governance",
                "is_temporary_rule": False,
            },
        ],
        "Organization Level": [
            {
                "id": "rule_org_1",
                "description": "All users must complete annual privacy and data protection training",
                "role": "Organization Level",
                "type": "governance",
                "is_temporary_rule": False,
            },
            {
                "id": "rule_org_2",
                "description": "Data retention policy: Student records must be retained for 7 years after graduation",
                "role": "Organization Level",
                "type": "governance",
                "is_temporary_rule": False,
            },
        ],
    }

    @classmethod
    def governance(cls, user_input: str, role: str) -> GovernanceResult:
        """Analyze user input, extract rules, and check for conflicts.

        This method:
        1. Extracts rules from user input (mock implementation)
        2. Saves them to temporary storage
        3. Checks for conflicts with existing temporary rules
        4. Returns enhanced prompt with analysis

        Args:
            user_input: User's description of rules to implement.
            role: Role name for which rules are being created.

        Returns:
            GovernanceResult with enhanced prompt, rules, and conflicts.
        """
        # Extract rules from user input (mock)
        new_rules = cls._extract_rules_mock(user_input, role)

        # Get all existing rules (committed + temporary) for this role
        committed_rules = cls._committed_rules.get(role, [])
        temporary_rules = cls._temp_rules.get(role, [])
        existing_rules = committed_rules + temporary_rules

        # Check for conflicts
        conflicts = cls._check_conflicts_mock(new_rules, existing_rules)

        # Add new rules to temporary storage
        if role not in cls._temp_rules:
            cls._temp_rules[role] = []
        cls._temp_rules[role].extend(new_rules)

        # Create enhanced prompt
        enhanced_prompt = cls._create_enhanced_prompt(
            user_input, new_rules, conflicts, role
        )

        return GovernanceResult(
            prompt=enhanced_prompt,
            rules=new_rules,
            conflicts=conflicts,
        )

    @classmethod
    def temporary_rules(cls, role: str) -> list[dict[str, Any]]:
        """Get all rules for a role (committed + temporary).

        This combines both committed (persistent) rules and temporary
        (session) rules for the specified role.

        Args:
            role: Role name to retrieve rules for.

        Returns:
            List of all rules for the specified role (committed + temporary).
        """
        committed = cls._committed_rules.get(role, [])
        temporary = cls._temp_rules.get(role, [])
        return committed + temporary

    @classmethod
    def apply_rules(cls, role: str) -> bool:
        """Apply (commit) temporary rules for a role.

        Moves temporary rules to committed storage, simulating persistence.

        Args:
            role: Role name to apply rules for.

        Returns:
            True if rules were successfully applied.
        """
        if role in cls._temp_rules and cls._temp_rules[role]:
            # Move temporary rules to committed storage
            # Mark them as no longer temporary (they're now persisted)
            if role not in cls._committed_rules:
                cls._committed_rules[role] = []

            for rule in cls._temp_rules[role]:
                # Create a copy and mark as committed
                committed_rule = rule.copy()
                committed_rule["is_temporary_rule"] = False
                cls._committed_rules[role].append(committed_rule)

            # Clear temporary storage
            del cls._temp_rules[role]
            return True
        return False

    @classmethod
    def clear_temporary_rules(cls, role: str) -> None:
        """Clear temporary rules for a role without applying.

        Useful for canceling a rule creation session.

        Args:
            role: Role name to clear temporary rules for.
        """
        if role in cls._temp_rules:
            del cls._temp_rules[role]

    @classmethod
    def _extract_rules_mock(
        cls, user_input: str, role: str
    ) -> list[dict[str, Any]]:
        """Mock rule extraction from user input.

        In the real implementation, this would use NLP/LLM to extract
        structured rules from natural language.

        Args:
            user_input: User's natural language rule description.
            role: Role name for the rules.

        Returns:
            List of extracted rules in structured format.
        """
        # Generate a unique ID for the rule based on total existing rules
        committed_count = len(cls._committed_rules.get(role, []))
        temporary_count = len(cls._temp_rules.get(role, []))
        total_count = committed_count + temporary_count

        # Use timestamp to ensure uniqueness
        rule_id = f"rule_{role.lower().replace(' ', '_')}_{total_count + 1}_{int(time.time())}"

        # Mock: Create a rule structure from the input
        # Real implementation would parse and structure the input properly
        return [
            {
                "id": rule_id,
                "description": user_input.strip(),
                "role": role,
                "type": "governance",
                "is_temporary_rule": True,
            }
        ]

    @classmethod
    def _check_conflicts_mock(
        cls,
        new_rules: list[dict[str, Any]],
        existing_rules: list[dict[str, Any]],
    ) -> list[str]:
        """Mock conflict detection between new and existing rules.

        In the real implementation, this would use semantic analysis
        to detect logical conflicts between rules.

        Args:
            new_rules: List of newly extracted rules.
            existing_rules: List of existing temporary rules.

        Returns:
            List of conflict descriptions (empty if no conflicts).
        """
        conflicts = []

        # Mock conflict detection: check for certain keywords
        # This is placeholder logic - real implementation would be sophisticated
        for new_rule in new_rules:
            new_desc = new_rule.get("description", "").lower()

            # Trigger conflict if specific keywords appear
            if "conflict" in new_desc or "contradiction" in new_desc:
                conflicts.append(
                    f"Rule '{new_rule['id']}' may conflict with existing governance policies"
                )

            # Check if similar rules already exist
            for existing_rule in existing_rules:
                existing_desc = existing_rule.get("description", "").lower()
                # Simple duplicate detection
                if new_desc == existing_desc:
                    conflicts.append(
                        f"Rule '{new_rule['id']}' appears to be a duplicate of '{existing_rule['id']}'"
                    )

        return conflicts

    @classmethod
    def _create_enhanced_prompt(
        cls,
        user_input: str,
        rules: list[dict[str, Any]],
        conflicts: list[str],
        role: str,
    ) -> str:
        """Create enhanced prompt for LLM with governance analysis.

        Args:
            user_input: Original user input.
            rules: Extracted rules.
            conflicts: Detected conflicts.
            role: Role name.

        Returns:
            Enhanced prompt string for LLM processing.
        """
        prompt_parts = [
            f"Governance analysis for role: {role}",
            f"\nUser request: {user_input}",
            "\n\nExtracted rules:",
        ]

        for idx, rule in enumerate(rules, 1):
            prompt_parts.append(
                f"  {idx}. [{rule.get('id')}] {rule.get('description', 'N/A')}"
            )

        if conflicts:
            prompt_parts.append("\n⚠️ Conflicts detected:")
            for conflict in conflicts:
                prompt_parts.append(f"  - {conflict}")
            prompt_parts.append(
                "\nPlease review these conflicts before proceeding."
            )
        else:
            prompt_parts.append("\n✓ No conflicts detected.")

        # Add current rule count
        committed_count = len(cls._committed_rules.get(role, []))
        temporary_count = len(cls._temp_rules.get(role, []))
        total_rules = committed_count + temporary_count
        prompt_parts.append(
            f"\nRule counts for '{role}': {committed_count} committed, {temporary_count} in session, {total_rules} total"
        )

        return "\n".join(prompt_parts)
