import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import { delegateCompactionToRuntime } from "openclaw/plugin-sdk/core";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createTestPluginApi } from "../../test/helpers/extensions/plugin-api.js";
import plugin, { AceContextEngine, resolveAceSessionStatePath } from "./index.js";

vi.mock("openclaw/plugin-sdk/core", () => ({
  delegateCompactionToRuntime: vi.fn(async (params: unknown) => ({
    ok: true,
    compacted: false,
    reason: "delegated",
    result: {
      tokensBefore:
        typeof params === "object" &&
        params !== null &&
        "currentTokenCount" in params &&
        typeof (params as { currentTokenCount?: unknown }).currentTokenCount === "number"
          ? ((params as { currentTokenCount: number }).currentTokenCount ?? 0)
          : 0,
      tokensAfter: 0,
    },
  })),
}));

const mockedDelegateCompactionToRuntime = vi.mocked(delegateCompactionToRuntime);
const tempDirs: string[] = [];

function makeMessage(role: "user" | "assistant", content: string): AgentMessage {
  return {
    role,
    content,
    timestamp: Date.now(),
  } as AgentMessage;
}

afterEach(async () => {
  mockedDelegateCompactionToRuntime.mockClear();
  await Promise.all(tempDirs.splice(0).map((dir) => fs.rm(dir, { recursive: true, force: true })));
});

describe("AceContextEngine", () => {
  it("persists a session sidecar and assembles prompt additions from it", async () => {
    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), "ace-context-engine-"));
    tempDirs.push(tempDir);

    const sessionFile = path.join(tempDir, "session.jsonl");
    const engine = new AceContextEngine();

    await engine.bootstrap({
      sessionId: "session-1",
      sessionKey: "agent:main:session-1",
      sessionFile,
    });

    await engine.afterTurn({
      sessionId: "session-1",
      sessionKey: "agent:main:session-1",
      sessionFile,
      prePromptMessageCount: 0,
      messages: [
        makeMessage("user", "Integrate ACE into OpenClaw without breaking legacy compaction."),
        makeMessage("assistant", "We will add extensions/ace and delegate compact() to runtime."),
      ],
    });

    const assembled = await engine.assemble({
      sessionId: "session-1",
      sessionKey: "agent:main:session-1",
      messages: [],
      prompt: "What is the ACE integration plan for OpenClaw compaction?",
    });

    expect(assembled.systemPromptAddition).toContain("ACE Session Context");
    expect(assembled.systemPromptAddition).toContain("extensions/ace");
    expect(assembled.systemPromptAddition).toContain("Last user goal");

    const persisted = JSON.parse(
      await fs.readFile(resolveAceSessionStatePath(sessionFile), "utf8"),
    ) as {
      turnCount: number;
      recentHighlights: Array<{ role: string; text: string }>;
    };
    expect(persisted.turnCount).toBe(1);
    expect(persisted.recentHighlights).toHaveLength(2);
    expect(persisted.recentHighlights[0]?.role).toBe("user");
  });

  it("delegates compact() to the runtime helper", async () => {
    const engine = new AceContextEngine();

    const result = await engine.compact({
      sessionId: "session-2",
      sessionKey: "agent:main:session-2",
      sessionFile: "/tmp/session-2.jsonl",
      tokenBudget: 2048,
      currentTokenCount: 1024,
      force: true,
    });

    expect(mockedDelegateCompactionToRuntime).toHaveBeenCalledWith(
      expect.objectContaining({
        sessionId: "session-2",
        sessionFile: "/tmp/session-2.jsonl",
        tokenBudget: 2048,
        currentTokenCount: 1024,
        force: true,
      }),
    );
    expect(result.ok).toBe(true);
    expect(result.compacted).toBe(false);
  });
});

describe("ACE plugin registration", () => {
  it("registers the ace context engine", () => {
    const registerContextEngine = vi.fn();

    plugin.register(
      createTestPluginApi({
        id: "ace",
        name: "ACE Context Engine",
        source: "test",
        config: {},
        runtime: {} as never,
        registerContextEngine,
      }),
    );

    expect(registerContextEngine).toHaveBeenCalledWith("ace", expect.any(Function));
  });
});
