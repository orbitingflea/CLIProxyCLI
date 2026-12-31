# CLIProxyCLI

CLIProxyCLI is a gateway on Linux for the Claude Code, Codex, and Antigravity command-line tools. Like an enterprise gateway, CLIProxyCLI keeps your account logins on one trusted machine and forwards requests from your other machines and sandboxes.

## Why CLIProxyCLI

Suppose you develop across several Linux machines or virtual machines and use subscription accounts for these tools. Without a gateway, you have to log in to every account directly on every machine.

That setup creates three problems:

- **Unexpected sign-outs.** Logins expire or drop at different times on different machines, interrupting your work and forcing you to check which machine lost its login.
- **Subscription changes.** Whenever you add a new subscription or cancel an old one, you have to log in or log out on every machine one by one.
- **Risk on untrusted machines.** Some virtual machines or sandboxes exist to run untrusted code or experimental agents. If you store real logins on an untrusted machine, any program on that machine can steal those logins.

A common workaround is an API converter such as [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI), which uses a CLI subscription's login to serve a generic API. However, turning a subscription into a generic API is generally not permitted under provider Terms of Service and puts your accounts at risk of suspension. It also relies on reverse-engineered protocol translation, which can break when a provider changes its backend protocol.

## How it works

CLIProxyCLI avoids protocol translation altogether. Instead of converting subscriptions into an API, it keeps each official CLI on its own protocol and replaces only the login credentials on forwarded requests. Because request bodies stay unchanged, backend protocol updates rarely break the gateway.

With CLIProxyCLI, you run one trusted machine as your "gateway host" and store all account logins there, adding or renewing them from the terminal or through a built-in web form. If you hold multiple subscriptions for the same tool, the gateway host automatically assigns each run across your accounts and favors accounts whose quota resets soonest.

Each client machine or sandbox connects to the gateway host with its own "client key", which you can restrict or revoke from the host at any time. Client machines never hold real logins. Instead, each official CLI sends its requests to the gateway host, which checks the client's access, inserts the real login, and forwards each request to that provider's official service. You can also run official CLIs on the gateway host itself through a client key.

Official CLIs already support corporate HTTPS proxies, and CLIProxyCLI works the same way across your own machines. Note that it is meant for managing your own subscriptions, not for violating provider Terms of Service or abusing provider services.

## Quick start

CLIProxyCLI requires Linux, Python 3.12 or later, and the official CLIs you want to use. The gateway host requires x86-64 Linux.

1. Clone this repository, check out the latest [GitHub Release](https://github.com/orbitingflea/CLIProxyCLI/releases), and run `pip install -e .` on the gateway host and on each client machine.
2. On the gateway host, install the prebuilt helper programs from that release onto your `PATH`, configure `~/.config/cliproxycli/config.toml`, log in to your accounts, and run `cliproxyclid`.
3. On each client machine, configure `~/.config/cliproxycli/hook.json` with the gateway address and client key, and start `cliproxycli-forwarder` to send provider requests to the gateway host and let other traffic connect directly. Between machines, send that connection over an encrypted tunnel such as WireGuard or SSH because client keys travel in plain HTTP. Then run `cliproxycli-hook terminal install` to add Bash wrappers so typing `claude`, `codex`, or `agy` launches each tool through the gateway. In scripts or other shells, run `cliproxycli-hook exec <cli>` instead.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
