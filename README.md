# session-title

Pi extension that generates a short title for a new session from the first real user prompt.

## What it does

- sets the saved Pi session name
- updates the terminal title to `pi - <title>`
- uses a small model for fast title generation

## Install

Global install is the default, so the extension becomes available across your Pi sessions.

```bash
pi install https://gitlab.com/fivn/cloudtrain-infrastructure/ai/pi-session-title.git
```

For a one-off test run without installing:

```bash
pi -e https://gitlab.com/fivn/cloudtrain-infrastructure/ai/pi-session-title.git
```

## Commands

This extension adds:

- `/rename-session <new-title>` - rename the current session manually
- `/session-title-debug` - show extension debug state

## Configuration

Optional settings file:

- global: `~/.pi/agent/extensions/session-title/settings.json`
- project: `.pi/extensions/session-title/settings.json`

Current example in this repo:

```json
{
  "smallModel": "github-copilot/gpt-5-mini"
}
```
