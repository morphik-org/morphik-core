# Managed app credentials

Each Docker Compose installation needs JWT_SECRET_KEY in its environment or
.env file. For an existing installation, check the effective key before
upgrading. Changing it without a migration invalidates existing credentials.
For a new installation use an independent random value such as the output of
openssl rand -hex 32. Leave SESSION_SECRET_KEY blank to derive a separate key,
or provision a different random value. Never commit keys.

Managed mode is opt-in. Set MORPHIK_MANAGED_AUTH to hosted for a service
that enforces account limits, or dedicated for self-hosted provisioning.
Disable bypass and LOCAL_URI_PASSWORD. Use HS256 and independent new random
JWT_SECRET_KEY and ADMIN_SERVICE_SECRET values of at least 32 bytes each.

1. Inventory valid registrations on each issuer, including clients that
   manage applications. Review unexpected registrations. Move management
   clients to a trusted server that authenticates the caller and checks
   organization membership and privileges. Use X-Morphik-Admin-Secret
   from that server only. Include both app_id and app_name on deletion.
2. For a transition, set LEGACY_APP_JWT_SECRET_KEY to the previous signing
   key. A prior data token needs a valid expiry and an exact match to the
   current registered app URI and version. This path reads the live database.
   Unregistered credentials require reissuance. Existing copies of a valid
   credential remain usable until revoked, expired or replaced.
3. Test a private canary, including reads, writes, rejection paths and plan
   limits. Switch issuers, workers and the management client together.
   Changing session keys can require a fresh sign-in. Keep the same key set
   and registration checks in the standby.
4. Rotate app credentials with each client. Once prior credentials are
   retired, remove LEGACY_APP_JWT_SECRET_KEY.
