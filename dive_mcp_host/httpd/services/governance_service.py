"""Service layer for governance rule management."""

import logging
from typing import Any

from .mgl_mock import MGL

logger = logging.getLogger(__name__)


class GovernanceService:
    """Service for handling governance rule creation and management.

    This service integrates the MGL package with the application's
    rule creation workflow.
    """

    @staticmethod
    async def process_rule_message(
        user_message: str,
        role: str,
    ) -> dict[str, Any]:
        """Process a user message for rule creation.

        This method:
        1. Calls MGL.governance() to analyze the input
        2. Returns the governance analysis for LLM processing

        Args:
            user_message: User's message describing rules.
            role: Role name for which rules are being created.

        Returns:
            Dictionary containing:
                - prompt: Enhanced prompt with governance analysis
                - rules: Extracted rules
                - conflicts: List of conflicts
                - has_conflicts: Boolean flag
        """
        try:
            # Call MGL governance to analyze the input
            result = MGL.governance(user_message, role)

            return {
                "prompt": result.prompt,
                "rules": result.rules,
                "conflicts": result.conflicts,
                "has_conflicts": len(result.conflicts) > 0,
            }

        except Exception as e:
            logger.error(f"Error processing rule message: {e}")
            raise

    @staticmethod
    async def get_temporary_rules(role: str) -> list[dict[str, Any]]:
        """Get current temporary rules for a role.

        Args:
            role: Role name to retrieve rules for.

        Returns:
            List of temporary rules.
        """
        try:
            return MGL.temporary_rules(role)
        except Exception as e:
            logger.error(f"Error retrieving temporary rules: {e}")
            raise

    @staticmethod
    async def apply_rules(role: str) -> dict[str, Any]:
        """Apply (commit) temporary rules for a role.

        Args:
            role: Role name to apply rules for.

        Returns:
            Dictionary with success status and message.
        """
        try:
            # Get count before applying
            rules = MGL.temporary_rules(role)
            rule_count = len(rules)

            # Apply the rules
            success = MGL.apply_rules(role)

            if success:
                return {
                    "success": True,
                    "message": f"Successfully applied {rule_count} rule(s) for role '{role}'",
                    "applied_count": rule_count,
                }
            else:
                return {
                    "success": False,
                    "message": f"No temporary rules found for role '{role}'",
                    "applied_count": 0,
                }

        except Exception as e:
            logger.error(f"Error applying rules: {e}")
            raise

    @staticmethod
    async def clear_temporary_rules(role: str) -> dict[str, Any]:
        """Clear temporary rules for a role without applying.

        Args:
            role: Role name to clear temporary rules for.

        Returns:
            Dictionary with success status and message.
        """
        try:
            # Get count before clearing
            rules = MGL.temporary_rules(role)
            rule_count = len(rules)

            # Clear the rules
            MGL.clear_temporary_rules(role)

            return {
                "success": True,
                "message": f"Cleared {rule_count} temporary rule(s) for role '{role}'",
                "cleared_count": rule_count,
            }

        except Exception as e:
            logger.error(f"Error clearing temporary rules: {e}")
            raise
