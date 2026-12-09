import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { controlledStream, doneEvent, json, mockFetch, SOURCES, streamResponse } from "./helpers";

/** Queries inside the conversation only (the hidden announcer repeats the answer). */
const main = () => within(screen.getByRole("main"));

async function ask(question = "How much annual leave?") {
  const user = userEvent.setup();
  await user.type(screen.getByLabelText("Your question"), `${question}{Enter}`);
  return user;
}

const answered = () => streamResponse([
  ["sources", { sources: SOURCES }],
  ["token", { text: "You get 18 days " }], ["token", { text: "of annual leave [S1]." }],
  ["done", doneEvent()]]);

describe("streaming answer", () => {
  it("shows Searching, then Writing with a cursor, then the finished answer", async () => {
    const s = controlledStream();
    mockFetch({ "/ask/stream": () => s.response });
    render(<App />);
    await ask();

    expect(await main().findByText("Searching documents")).toBeTruthy();
    await act(async () => s.send("sources", { sources: SOURCES }));
    expect(await main().findByText("Writing answer")).toBeTruthy();
    await act(async () => s.send("token", { text: "You get 18" }));
    const text = await main().findByText(/You get 18/);
    expect(text.getAttribute("aria-busy")).toBe("true");
    expect(text.querySelector(".cursor")).not.toBeNull();

    await act(async () => { s.send("done", doneEvent()); s.close(); });
    await waitFor(() => expect(main().queryByText("Writing answer")).toBeNull());
    const final = main().getByText(/You get 18 days of annual leave/);
    expect(final.getAttribute("aria-busy")).toBe("false");
    expect(final.querySelector(".cursor")).toBeNull();
  });

  it("says that each question is answered on its own", () => {
    mockFetch({});
    render(<App />);
    expect(main().getByText(/Each question is answered on its own/)).toBeTruthy();
  });
});

describe("citations and sources", () => {
  it("turns [S1] into a button that highlights and focuses its source card", async () => {
    mockFetch({ "/ask/stream": answered });
    render(<App />);
    const user = await ask();
    const cite = await screen.findByRole("button", { name: "S1: leave-policy.pdf, page 2" });
    expect(cite.textContent).toBe("S1");

    await user.click(cite);           // narrow layout (no matchMedia): sources open inline
    const card = document.getElementById("source-1-S1")!;
    await waitFor(() => expect(card.className).toContain("is-highlighted"));
    expect(document.activeElement).toBe(card);
    expect(within(card).getByText("leave-policy.pdf")).toBeTruthy();
    expect(within(card).getByText("page 2")).toBeTruthy();
  });

  it("never renders answer text as HTML", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: SOURCES }], ["token", { text: "<img src=x onerror=alert(1)> [S1]" }],
      ["done", doneEvent({ answer: "<img src=x onerror=alert(1)> [S1]" })]]) });
    render(<App />);
    await ask();
    expect(await main().findByText(/<img src=x onerror=alert\(1\)>/)).toBeTruthy();
    expect(document.querySelector("img")).toBeNull();
  });

  it("shows ids that were not sent as plain text, not buttons", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: SOURCES }], ["done", doneEvent({ answer: "Maybe [S9].", grounded: false })]]) });
    render(<App />);
    await ask();
    const bad = await main().findByText("S9");
    expect(bad.tagName).toBe("SPAN");
    expect(screen.queryByRole("button", { name: /^S9:/ })).toBeNull();
  });

  it("long source text is clamped with a Show more toggle", async () => {
    mockFetch({ "/ask/stream": answered });
    render(<App />);
    const user = await ask();
    await user.click(await screen.findByRole("button", { name: /Sources \(2\)/ }));
    const more = screen.getByRole("button", { name: "Show more" });
    expect(more.getAttribute("aria-expanded")).toBe("false");
    await user.click(more);
    expect(screen.getByRole("button", { name: "Show less" }).getAttribute("aria-expanded")).toBe("true");
  });
});

describe("states", () => {
  it("not found by the gate: says the LLM was not called, with suggestions", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: [] }],
      ["done", doneEvent({ answer: "I couldn't find this", grounded: false, reason: "below_threshold",
                           gate: "both_failed", model: null, llm_calls: "-", citations: [] })]]) });
    render(<App />);
    await ask("What is the travel allowance?");
    expect(await main().findByText("Nothing relevant found")).toBeTruthy();
    expect(main().getByText("the language model was not called")).toBeTruthy();
    expect(main().getByText(/switch the role to HR/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Copy answer" })).toBeNull();

    // switching role afterwards doesn't change what that answer card says
    await userEvent.setup().click(screen.getByRole("radio", { name: "HR" }));
    expect(main().getByText(/switch the role to HR/)).toBeTruthy();
  });

  it("not found by the model: says the model read the passages", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: SOURCES }],
      ["done", doneEvent({ answer: "I couldn't find this", grounded: false, reason: "model_not_found", citations: [] })]]) });
    render(<App />);
    await ask();
    expect(await main().findByText(/no answer in them/)).toBeTruthy();
  });

  it("busy 503: counts down Retry-After, then retries", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let calls = 0;
    mockFetch({ "/ask/stream": () => (++calls === 1
      ? json(503, { detail: "The model is busy, please try again" }, { "Retry-After": "3" })
      : answered()) });
    render(<App />);
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    await user.type(screen.getByLabelText("Your question"), "q{Enter}");

    expect(await main().findByText("The model is busy")).toBeTruthy();
    const button = screen.getByRole("button", { name: "Retry in 3 s" }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    await act(async () => { vi.advanceTimersByTime(3000); });
    const retry = screen.getByRole("button", { name: "Retry" }) as HTMLButtonElement;
    expect(retry.disabled).toBe(false);
    await user.click(retry);
    expect(await main().findByText(/You get 18 days of annual leave/)).toBeTruthy();
    expect(main().queryByText("The model is busy")).toBeNull();
    vi.useRealTimers();
  });

  it("interrupted: keeps the partial answer and offers Retry", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: SOURCES }], ["token", { text: "You get 18" }],
      ["error", { message: "The answer was interrupted, please try again", retryable: true, partial: true }]]) });
    render(<App />);
    await ask();
    expect(await main().findByText("Answer interrupted")).toBeTruthy();
    expect(main().getByText(/You get 18/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
  });

  it("grounded=false answer shows a warning badge", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: SOURCES }], ["done", doneEvent({ answer: "You get 18 days.", grounded: false, citations: [] })]]) });
    render(<App />);
    await ask();
    expect(await main().findByText(/No valid citations/)).toBeTruthy();
  });

  it("empty embedding 502: explains that nothing was searched", async () => {
    mockFetch({ "/ask/stream": () => json(502, { detail: "The embedding service returned an empty vector; nothing was searched or stored." }) });
    render(<App />);
    await ask();
    expect(await main().findByText("Search could not run")).toBeTruthy();
    expect(main().getByText("The embedding service returned an empty vector; nothing was searched or stored.")).toBeTruthy();
    expect(main().getByText(/Rephrasing usually helps/)).toBeTruthy();
  });

  it("bad role 400: shows the message, no retry", async () => {
    mockFetch({ "/ask/stream": () => json(400, { detail: "Unknown role" }) });
    render(<App />);
    await ask();
    expect(await main().findByText("Unknown role")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
  });
});

describe("how this answer was made", () => {
  it("shows model, attempt chain, gate and timings from the done event", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([
      ["sources", { sources: SOURCES }],
      ["done", doneEvent({ llm_calls: "main:timeout:6001ms,retry:200:850ms" })]]) });
    render(<App />);
    await ask();
    const panel = (await main().findByText("How this answer was made")).closest("details")!;
    expect(within(panel).getByText("gemini-3.5-flash-lite")).toBeTruthy();
    const calls = within(panel).getByRole("list", { name: "Model calls in order" });
    expect(calls.textContent).toBe("maintimed out6.0 sretryOK850 ms");
    expect(within(panel).getByText(/both the reranker and the vector similarity/)).toBeTruthy();
    expect(within(panel).getByRole("rowheader", { name: "Rerank" })).toBeTruthy();
    expect(panel.querySelectorAll("rect.bar")).toHaveLength(6);
  });
});

describe("role switch", () => {
  it("sends the chosen role as X-User-Role", async () => {
    const fetch = mockFetch({ "/ask/stream": answered });
    render(<App />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("radio", { name: "HR" }));
    expect(screen.getByText("Switched to HR.")).toBeTruthy();
    await user.type(screen.getByLabelText("Your question"), "q{Enter}");
    await main().findByText(/You get 18 days/);
    expect((fetch.mock.calls[0]![1]!.headers as Record<string, string>)["X-User-Role"]).toBe("hr");
    expect(main().getByText("asked as HR")).toBeTruthy();
  });

  it("the PAN chip switches to HR visibly, then asks as HR", async () => {
    const fetch = mockFetch({ "/ask/stream": answered });
    render(<App />);
    const user = userEvent.setup();
    expect((screen.getByRole("radio", { name: "Employee" }) as HTMLInputElement).checked).toBe(true);
    await user.click(screen.getByRole("button", { name: /PAN of employee NTPL-EMP-1132 \(as HR\)/ }));
    expect((screen.getByRole("radio", { name: "HR" }) as HTMLInputElement).checked).toBe(true);
    expect(screen.getByText("Switched to HR.")).toBeTruthy();
    await main().findByText(/You get 18 days/);
    const init = fetch.mock.calls[0]![1]!;
    expect((init.headers as Record<string, string>)["X-User-Role"]).toBe("hr");
    expect(JSON.parse(init.body as string).question).toBe("What is the PAN number of employee NTPL-EMP-1132?");
  });
});

describe("document library", () => {
  it("lists the documents for the current role and refetches when the role changes", async () => {
    const fetch = mockFetch({
      "/documents": (init) => {
        const role = (init!.headers as Record<string, string>)["X-User-Role"];
        const docs = [{ filename: "leave-policy.pdf", pages: 3, chunks: 5, roles: ["all"] }];
        if (role === "hr") docs.push({ filename: "salary-bands.pdf", pages: 2, chunks: 4, roles: ["hr"] });
        return json(200, { documents: docs });
      },
    });
    render(<App />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Documents" }));
    const dialog = screen.getByRole("dialog", { name: "Document library", hidden: true });
    expect(await within(dialog).findByText("leave-policy.pdf")).toBeTruthy();
    expect(within(dialog).queryByText("salary-bands.pdf")).toBeNull();

    await user.click(screen.getByRole("radio", { name: "HR", hidden: true }));
    expect(await within(dialog).findByText("salary-bands.pdf")).toBeTruthy();
    expect(fetch.mock.calls.map((c) => (c[1]!.headers as Record<string, string>)["X-User-Role"])).toEqual(["all", "hr"]);
  });
});

describe("feedback and copy", () => {
  it("thumbs are shown only with a run_id and post to /feedback", async () => {
    const fetch = mockFetch({ "/ask/stream": answered, "/feedback": () => json(202, { status: "accepted" }) });
    render(<App />);
    const user = await ask();
    await user.click(await screen.findByRole("button", { name: "Helpful" }));
    expect(await main().findByText("Thanks for the feedback.")).toBeTruthy();
    const post = fetch.mock.calls.find((c) => c[0] === "/feedback")!;
    expect(JSON.parse(post[1]!.body as string)).toEqual({ run_id: doneEvent().run_id, score: 1 });
    expect(screen.getByRole("button", { name: "Helpful" }).getAttribute("aria-pressed")).toBe("true");
  });

  it("no run_id: no thumbs", async () => {
    mockFetch({ "/ask/stream": () => streamResponse([["sources", { sources: SOURCES }], ["done", doneEvent({ run_id: null })]]) });
    render(<App />);
    await ask();
    await screen.findByRole("button", { name: "Copy answer" });
    expect(screen.queryByRole("button", { name: "Helpful" })).toBeNull();
  });

  it("copy writes the answer as plain text", async () => {
    mockFetch({ "/ask/stream": answered });
    render(<App />);
    const user = await ask();
    const writeText = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue();
    await user.click(await screen.findByRole("button", { name: "Copy answer" }));
    expect(writeText).toHaveBeenCalledWith("You get 18 days of annual leave [S1].");
    expect(await main().findByText("Copied")).toBeTruthy();
  });
});
