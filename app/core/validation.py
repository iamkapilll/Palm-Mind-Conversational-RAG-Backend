def normalize_email_address(value: str) -> str:
    """Trim and validate the basic structure of an email address."""

    email = value.strip()
    local_part, separator, domain = email.partition("@")
    if (
        not separator
        or not local_part
        or not domain
        or "@" in domain
        or any(character.isspace() for character in email)
    ):
        raise ValueError("A valid email address is required.")

    return email
