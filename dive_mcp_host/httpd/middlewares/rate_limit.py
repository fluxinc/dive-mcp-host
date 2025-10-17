"""Rate limiting middleware for API endpoints."""

import logging
import os
import time
from collections import defaultdict
from functools import wraps

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)


class RateLimiter:
    """Simple in-memory rate limiter for API endpoints."""

    def __init__(self):
        """Initialize the rate limiter."""
        self.requests = defaultdict(list)
        self.default_limit = int(os.getenv("INVITATION_RATE_LIMIT", "10"))
        self.window_seconds = 60  # 1 minute window

    def is_rate_limited(self, key: str, limit: int | None = None) -> bool:
        """Check if a key is rate limited.

        Args:
            key: Identifier for the rate limit (e.g., user ID + endpoint).
            limit: Maximum number of requests allowed (default from env).

        Returns:
            True if rate limited, False otherwise.
        """
        limit = limit or self.default_limit
        now = time.time()
        window_start = now - self.window_seconds

        # Clean old requests
        self.requests[key] = [
            req_time for req_time in self.requests[key] if req_time > window_start
        ]

        # Check if limit exceeded
        if len(self.requests[key]) >= limit:
            return True

        # Add current request
        self.requests[key].append(now)
        return False

    def get_remaining(self, key: str, limit: int | None = None) -> int:
        """Get remaining requests for a key.

        Args:
            key: Identifier for the rate limit.
            limit: Maximum number of requests allowed.

        Returns:
            Number of remaining requests.
        """
        limit = limit or self.default_limit
        now = time.time()
        window_start = now - self.window_seconds

        # Clean old requests
        self.requests[key] = [
            req_time for req_time in self.requests[key] if req_time > window_start
        ]

        return max(0, limit - len(self.requests[key]))


# Global rate limiter instance
rate_limiter = RateLimiter()


def rate_limit(limit: int | None = None):
    """Decorator to apply rate limiting to an endpoint.

    Args:
        limit: Maximum number of requests allowed per minute (default from env).

    Returns:
        Decorated function with rate limiting.
    """

    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Extract request and user from kwargs
            request: Request | None = kwargs.get("request")
            current_user = kwargs.get("current_user") or kwargs.get("admin")

            if not request or not current_user:
                # If we can't identify the user, allow the request
                return await func(*args, **kwargs)

            # Create rate limit key
            endpoint = request.url.path
            user_id = current_user.id if hasattr(current_user, "id") else str(current_user)
            key = f"{user_id}:{endpoint}"

            # Check rate limit
            if rate_limiter.is_rate_limited(key, limit):
                remaining = rate_limiter.get_remaining(key, limit)
                logger.warning(
                    f"Rate limit exceeded for user {user_id} on {endpoint}"
                )
                raise HTTPException(
                    status_code=429,
                    detail={
                        "error": "Rate limit exceeded",
                        "message": f"Too many requests. Please try again in a minute.",
                        "remaining": remaining,
                        "limit": limit or rate_limiter.default_limit,
                    },
                )

            # Add rate limit headers to response
            remaining = rate_limiter.get_remaining(key, limit)
            if hasattr(request.state, "rate_limit_remaining"):
                request.state.rate_limit_remaining = remaining

            return await func(*args, **kwargs)

        return wrapper

    return decorator
