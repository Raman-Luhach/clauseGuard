# Nobody Reads the Terms. So I Built Something That Does.

## How I turned a legal-risk classifier into an assistant you can question, and why the language model never gets the final word on what's risky

![](images/01-cover.png)
*ClauseGuard reading GitHub's Terms of Service: risky clauses highlighted in the document, explained on the right.*

You have agreed to thousands of pages of legal text. Terms of service, privacy policies, the contract a client sent over at 11 p.m. You scrolled, you clicked "I agree", and you moved on. So did I.

The problem isn't laziness. These documents are long, written for lawyers, and the one clause that matters is buried in section 14(c). ClauseGuard started as a course project with a simple goal: read the document for you, find the clauses that could hurt you, and explain them in plain English.

This is the story of how it went from a one-way risk report to an assistant you can actually talk to, and the design rule that kept it honest along the way.

---

## The foundation: classifiers that know legal language

ClauseGuard handles three kinds of documents, and each gets its own model, trained on a public dataset that legal experts annotated:

- **Terms of service:** LEGAL-BERT, fine-tuned on UNFAIR-ToS, labels sentences such as unilateral termination, arbitration and limitation of liability.
- **Privacy policies:** PrivBERT, fine-tuned on OPP-115, labels paragraphs about data sharing, retention, your choices and your rights.
- **Contracts:** LEGAL-BERT again, fine-tuned on CUAD, labels clauses such as non-competes, uncapped liability and automatic renewal.

A small router guesses which kind of document you uploaded, and you can always override it. Every label maps to a risk group and a severity, the document gets a score from 0 to 100, and each flagged clause gets a short explanation. The models are exported to ONNX, so the whole thing runs on an ordinary laptop CPU.

That worked. But it had an obvious limitation.

> A report tells you what is risky. It can't answer the question you actually have.

"Can they share my data with advertisers?" "What happens if I cancel early?" "Did the new version of this policy get worse?" A static report can't answer any of these. So I set out to turn ClauseGuard into an interactive assistant.

---

## The one rule I didn't break

Adding a large language model to a legal tool is risky in its own way. LLMs are fluent, confident and occasionally wrong, which is a bad combination when someone is deciding whether to sign something.

So I set one rule before writing any code:

**The fine-tuned classifiers stay the source of truth for risk. The language model explains, answers and plans. It never decides on its own whether a clause is risky.**

![](images/02-architecture.png)
*The classifiers sit at the centre. Everything new is a layer on top of their output.*

Every new feature is built on that rule. And every feature has to keep working when no language model is available at all.

---

## The protections that aren't there

The most dangerous part of a document is sometimes what it leaves out. A privacy policy that never mentions deleting your data is worth knowing about, even though no single sentence in it is "risky".

ClauseGuard now checks every document against a checklist of protections a reader would reasonably expect: notice before the terms change, a way to cancel, a cap on liability, a cure period before a contract can be ended for breach, and so on.

The tricky part is negation. "We will notify you before changes" is a protection. "We may change these terms at any time without notice" is the opposite, yet the two share most of their words. Each check combines the classifier's labels with patterns that explicitly rule out negated wording. "No refunds", "without notice" and "cannot be deleted" never count as protections.

![](images/03-protection-check.png)
*A real supply agreement: six expected protections found, each linked to the clause that provides it. Two are missing.*

On the hand-checked test documents, the checklist matched the correct answer 25 times out of 25.

---

## Ask the document

The feature most people will reach for first is the question box. Type "Can I have my data deleted?" and ClauseGuard answers using only the document in front of it.

Under the hood this is retrieval-augmented generation. The clauses most relevant to the question are retrieved, and only those clauses, never the whole document, are passed to Claude, which writes a short answer and cites the clauses it relied on.

The interesting part is what happens before the answer reaches you. ClauseGuard checks it:

1. Every cited clause must be one the retriever actually returned. Anything else is removed.
2. An answer that claims to have found something must cite at least one real clause.
3. Every number in the answer must appear in the question or in the cited clauses.

If the answer fails, you get the relevant clauses instead of a confident paragraph that might be wrong. If nothing in the document is relevant, ClauseGuard says so rather than guessing.

![](images/05-ask.png)
*Every answer points back to numbered clauses. Click one and it is highlighted in the document.*

### The bug that tests caught

The number check found a problem in its own code. Answers cite clauses as "[C3]", and the check was reading the "3" as a number that didn't appear in the clause. So it rejected every answer that cited a clause, which is every good answer. A unit test with a fake language model caught it before any real request was ever sent. It's a small bug, and a good reminder to test your guardrails as carefully as your features.

### Retrieval is harder than it looks

My first retriever used sentence embeddings, and on my test questions it found the right clause in its top six results 81% of the time, and in first place only about half the time. The failures had a pattern I didn't expect.

Ask "Can GitHub change these terms?" and the top results were all sentences that mentioned GitHub, not sentences about changing the terms. The company's name appears in hundreds of clauses, and it was drowning out everything else.

Three changes fixed most of it:

- **Neutralising the company name.** The dominant proper name in a document is replaced with "the company", in both the clauses and the question.
- **Using the classifiers to help retrieval.** A clause the model flagged as "Unilateral change" is indexed along with that label and its definition, so a question in everyday words can reach it.
- **Re-ranking.** A cross-encoder reads the question and each candidate clause together and reorders them.

The right clause now appears in the top six for 96% of the test questions.

---

## What changed between two versions?

Companies update their terms all the time, and the email always says "we've updated our terms" and nothing else. ClauseGuard compares two documents, or two versions of the same one, clause by clause.

Identical sentences are paired first. The rest are matched by meaning, using embeddings and an optimal one-to-one assignment, so a reworded clause shows up as "changed" rather than as one removal plus one addition. Both versions are classified by the same model, so every change comes with a risk direction: riskier, less risky, or neutral.

![](images/06a-compare-verdict.png)

![](images/06-compare.png)
*A contract update: a non-compete and a $500,000 termination fee added, and a mutual notice period made one-sided.*

One lesson here came from privacy policies, which are classified by paragraph. Removing a single sentence changed how the neighbouring paragraphs were grouped, so the comparison reported changes that never happened. Comparing sentence by sentence, while keeping each paragraph's labels, fixed it. On five hand-prepared document pairs, including one with only formatting changes and one with a section moved, ClauseGuard found all 12 real edits and reported zero changes that weren't there.

---

## Before you agree

For every high-risk clause, ClauseGuard now suggests what to do next: questions to ask the other party, and points to consider before signing. Each explanation is also split into three parts: what the clause says, what it means for you, and why it was flagged.

![](images/04-before-you-agree.png)
*A limitation-of-liability clause, with questions to raise before you accept it.*

The suggestions are deliberately neutral. They help you ask better questions; they don't tell you whether to sign. Every output carries the same line: this is not legal advice.

---

## An agent that plans the analysis

The last piece ties everything together. Instead of a fixed pipeline, an agent built on Claude decides which tools to call for a request. It has seven: the router, the classifiers, the risk scorer, the retriever, the protection check, the comparator and the explainer.

Ask it to "compare the old and new privacy policy and tell me if anything got worse", and it routes both documents, runs the comparison and explains the changes that matter.

Agents need firm limits, so this one has a fixed set of tools, a cap on steps, and a time budget. Tools return clauses, never whole documents. The final answer must cite clauses in the form "[B:C43]", and each citation is checked against the clauses the tools actually returned during that run. If the language model fails, refuses or runs out of steps, a fixed planner runs the same checks, so you still get an answer.

---

## How well does it work?

I built small evaluation sets by hand: 32 questions on real documents (6 of which the document doesn't answer), 5 document pairs with known edits, and hand-checked protection results.

![](images/07-results.png)
*Results without the language model in the loop. The classifiers' recall is on held-out test data from each dataset.*

These numbers are measured with no language model involved. That's deliberate: the foundation has to hold up on its own.

There are honest weak spots too. Contracts are the hardest document type; the contract model catches 61% of risky clauses, compared with 87% for terms of service and 94% for privacy policies. And retrieval still misses some questions. "Does GitHub sell my personal data?" ranks the clauses that actually answer it below more generic ones about personal data.

---

## What I'd tell anyone building something similar

**Decide what the model is allowed to decide.** Writing down "the classifiers are the source of truth" early made every later design choice easier.

**Verify outputs instead of trusting prompts.** Checking citations and numbers in code is more reliable than asking the model to be careful.

**Build the fallback first.** Every feature works without an LLM. That made the system easier to test, and an API outage doesn't take it down.

**Look at your failures.** The retrieval fix came from reading the wrong answers one by one, not from swapping models.

---

ClauseGuard won't replace a lawyer, and it isn't trying to. What it can do is make sure that the next time you click "I agree", you know which three clauses were worth reading.

*ClauseGuard is an NLP course project (Industry Track). It is not legal advice; check important decisions with a qualified professional.*

**Tags:** Natural Language Processing · Machine Learning · Legal Tech · Retrieval Augmented Generation · AI Agents
