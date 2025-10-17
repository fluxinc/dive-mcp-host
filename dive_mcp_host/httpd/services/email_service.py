"""Email service for sending templated emails with retry mechanism."""

import logging
import os
import smtplib
import uuid
from datetime import UTC, datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database.auth_models import EmailQueue

logger = logging.getLogger(__name__)


class EmailService:
    """Service for email operations with SMTP integration."""

    def __init__(self):
        """Initialize the EmailService."""
        self.smtp_host = os.getenv("SMTP_HOST")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_user = os.getenv("SMTP_USER")
        self.smtp_password = os.getenv("SMTP_PASSWORD")
        self.smtp_from_email = os.getenv("SMTP_FROM_EMAIL", "noreply@example.com")
        self.smtp_from_name = os.getenv("SMTP_FROM_NAME", "Dive App")
        self.max_retries = int(os.getenv("EMAIL_MAX_RETRIES", "3"))
        self.app_url = os.getenv("APP_URL", "http://localhost:7777")

    def is_configured(self) -> bool:
        """Check if SMTP is properly configured.

        Returns:
            True if SMTP is configured, False otherwise.
        """
        return bool(
            self.smtp_host and self.smtp_user and self.smtp_password
        )

    async def queue_email(
        self,
        session: AsyncSession,
        recipient_email: str,
        subject: str,
        body_html: str,
        body_text: str,
    ) -> EmailQueue:
        """Queue an email for sending.

        Args:
            session: Database session.
            recipient_email: Email address of recipient.
            subject: Email subject line.
            body_html: HTML version of email body.
            body_text: Plain text version of email body.

        Returns:
            Created EmailQueue instance.
        """
        email_queue = EmailQueue(
            id=str(uuid.uuid4()),
            recipient_email=recipient_email,
            subject=subject,
            body_html=body_html,
            body_text=body_text,
            status="pending",
            retry_count=0,
            max_retries=self.max_retries,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        session.add(email_queue)
        await session.commit()
        await session.refresh(email_queue)

        logger.info(f"Email queued: recipient={recipient_email}, subject={subject}")

        return email_queue

    def send_email(
        self,
        recipient_email: str,
        subject: str,
        body_html: str,
        body_text: str,
    ) -> bool:
        """Send an email via SMTP.

        Args:
            recipient_email: Email address of recipient.
            subject: Email subject line.
            body_html: HTML version of email body.
            body_text: Plain text version of email body.

        Returns:
            True if email sent successfully, False otherwise.
        """
        if not self.is_configured():
            logger.warning("SMTP not configured, email not sent")
            return False

        try:
            # Create message
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = f"{self.smtp_from_name} <{self.smtp_from_email}>"
            msg["To"] = recipient_email

            # Attach plain text and HTML versions
            part_text = MIMEText(body_text, "plain")
            part_html = MIMEText(body_html, "html")
            msg.attach(part_text)
            msg.attach(part_html)

            # Send email
            with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
                server.starttls()
                server.login(self.smtp_user, self.smtp_password)
                server.send_message(msg)

            logger.info(f"Email sent successfully: recipient={recipient_email}")
            return True

        except Exception as e:
            logger.error(f"Failed to send email to {recipient_email}: {e}")
            return False

    async def process_queue(self, session: AsyncSession, email_id: str) -> bool:
        """Process a queued email and attempt to send it.

        Args:
            session: Database session.
            email_id: Email queue ID to process.

        Returns:
            True if email sent successfully, False otherwise.
        """
        # Get email from queue
        result = await session.execute(
            select(EmailQueue).where(EmailQueue.id == email_id)
        )
        email_queue = result.scalar_one_or_none()

        if not email_queue:
            logger.error(f"Email queue entry not found: {email_id}")
            return False

        if email_queue.status == "sent":
            logger.info(f"Email already sent: {email_id}")
            return True

        # Attempt to send
        success = self.send_email(
            recipient_email=email_queue.recipient_email,
            subject=email_queue.subject,
            body_html=email_queue.body_html,
            body_text=email_queue.body_text,
        )

        # Update queue status
        if success:
            email_queue.status = "sent"
            email_queue.sent_at = datetime.now(UTC)
        else:
            email_queue.retry_count += 1
            if email_queue.retry_count >= email_queue.max_retries:
                email_queue.status = "failed"
                email_queue.error_message = "Maximum retry attempts exceeded"
            else:
                email_queue.status = "retrying"

        email_queue.updated_at = datetime.now(UTC)
        await session.commit()

        return success

    async def send_invitation_email(
        self,
        session: AsyncSession,
        recipient_email: str,
        temporary_password: str,
        organization_name: str,
    ) -> tuple[bool, str | None]:
        """Send a user invitation email with temporary credentials.

        This method queues the email in the database but does NOT commit the session.
        The caller is responsible for committing the transaction.
        The email is sent immediately without waiting for queue processing.

        Args:
            session: Database session.
            recipient_email: Email address of new user.
            temporary_password: Temporary password for new user.
            organization_name: Name of the organization.

        Returns:
            Tuple of (success, email_queue_id).
        """
        subject = f"Welcome to {organization_name} - Your Account Has Been Created"

        body_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background-color: #E94200; color: white; padding: 20px; text-align: center; }}
                .content {{ padding: 20px; background-color: #f9fafb; }}
                .credentials {{ background-color: white; padding: 15px; margin: 20px 0; border-left: 4px solid #E94200; }}
                .footer {{ text-align: center; padding: 20px; color: #666; font-size: 12px; }}
                .button {{ display: inline-block; padding: 12px 24px; background-color: #E94200; color: white; text-decoration: none; border-radius: 6px; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>Welcome to {organization_name}!</h1>
                </div>
                <div class="content">
                    <p>Hello,</p>
                    <p>An administrator has created an account for you. Here are your temporary login credentials:</p>

                    <div class="credentials">
                        <p><strong>Email:</strong> {recipient_email}</p>
                        <p><strong>Temporary Password:</strong> {temporary_password}</p>
                    </div>

                    <p><strong>Important:</strong> You will be required to change this password upon your first login.</p>

                    <p style="text-align: center;">
                        <a href="{self.app_url}/#/login" class="button">Log In Now</a>
                    </p>

                    <p><strong>First Login Instructions:</strong></p>
                    <ol>
                        <li>Click the "Log In Now" button above or navigate to the login page</li>
                        <li>Enter your email and temporary password</li>
                        <li>You'll be prompted to create a new password</li>
                        <li>Choose a strong password (minimum 8 characters)</li>
                    </ol>

                    <p>If you have any questions, please contact your administrator.</p>
                </div>
                <div class="footer">
                    <p>This is an automated message. Please do not reply to this email.</p>
                </div>
            </div>
        </body>
        </html>
        """

        body_text = f"""
Welcome to {organization_name}!

An administrator has created an account for you. Here are your temporary login credentials:

Email: {recipient_email}
Temporary Password: {temporary_password}

IMPORTANT: You will be required to change this password upon your first login.

First Login Instructions:
1. Navigate to {self.app_url}/#/login
2. Enter your email and temporary password
3. You'll be prompted to create a new password
4. Choose a strong password (minimum 8 characters)

If you have any questions, please contact your administrator.

---
This is an automated message. Please do not reply to this email.
© 2025 {organization_name}. All rights reserved.
        """

        # Attempt to send immediately (synchronous SMTP, no DB operations)
        success = self.send_email(
            recipient_email=recipient_email,
            subject=subject,
            body_html=body_html,
            body_text=body_text,
        )

        # Create email queue record without committing
        email_queue = EmailQueue(
            id=str(uuid.uuid4()),
            recipient_email=recipient_email,
            subject=subject,
            body_html=body_html,
            body_text=body_text,
            status="sent" if success else "failed",
            retry_count=0,
            max_retries=self.max_retries,
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            sent_at=datetime.now(UTC) if success else None,
            error_message=None if success else "Failed to send email on first attempt",
        )
        session.add(email_queue)
        # Note: NOT committing here - caller will commit

        logger.info(
            f"Email {'sent' if success else 'failed'}: "
            f"recipient={recipient_email}, subject={subject}"
        )

        return success, email_queue.id
