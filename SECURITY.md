# Security and privacy

This experimental integration operates a physical robot and handles microphone
and camera data. Run it on a trusted local network with one controller per robot.

The default vision HTTP server listens on all interfaces at port 8088 and serves
`/stream` and `/present` without authentication. The music visualizer defaults to
all interfaces at port 8090. The local mesh profile binds to loopback at 20380;
the LAN profile listens on all interfaces. Do not expose these ports directly to
the public Internet. A scope name is a routing boundary, not authentication.
Use a firewall or authenticated tunnel when remote access is necessary.

Camera JPEGs go to the configured detection endpoint when vision inference is
enabled. PCM goes to the host over the mesh; configured ASR, TTS and model providers
may process audio/text outside the machine. Review your selected providers before
recording people. `/present` can disclose recognized identities. Local recordings,
stream indexes, logs and Ghost memories may also contain private information.

Keep API keys in the launch environment or ignored local files. `.gitignore` does
not remove files already tracked or secrets from Git history. If a secret has been
committed, revoke it and review history before publishing.

For a vulnerability, use GitHub's **Report a vulnerability** on the eventual public
repository when private reporting is enabled. Until then contact the repository
maintainer through an existing private channel. Do not include tokens, recordings,
identifiable faces or private network details in public issues. No dedicated
security mailbox or response SLA has been established yet.
