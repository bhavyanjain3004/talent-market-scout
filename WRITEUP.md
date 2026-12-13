# Writeup

## Architecture

intake → clarify (Pause 1) → plan (Pause 2) → fetch/broaden → stats + parallel skills → brief

I built the agent as a LangGraph state graph where everything passes through one typed state. I wanted the graph to keep track of conversation history, fetched postings, skills, and run notes using append reducers so parallel branches and retries never overwrite what was already collected.

The main idea I stuck to was keeping all the math in plain Python and using the LLM only where language understanding actually helps. All the filtering, deduplication, salary medians, IQRs, confidence tags, and outlook labels happen in Python code. The LLM only handles four small jobs: reading the user's first query, firing the Adzuna search tool, pulling extra tech skills from batches of postings, and writing the summary prose around placeholders like {median_salary} and {n_postings} which Python fills in afterward. That way the model cant hallucinate fake numbers or contradict the stats. For reliability, I wrapped Gemini with retries, a Groq fallback, and a schema repair loop if JSON parsing fails.

## Human-in-the-loop
The agent has two pauses using LangGraph's interrupt() and resumes on the same thread with Command(resume=...). I also added a small in-memory store to remember a user's country preference across runs.

The first pause only triggers if the request is actually vague or unsupported, like asking for just "Engineer" or an ambiguous city like "Manchester" or an unsupported city like "Berlin". If the user gives another vague answer like "idk", it re-asks once and then moves on with a stated assumption in the run notes. The second pause happens right before any Adzuna API call is made so the user can review or edit the job titles, location, days window, or target postings. Both interrupt calls sit at the very top of their nodes with no side effects before them, because LangGraph re-runs a paused node from line 1 when resuming and I didnt want duplicate notes or double API calls.

## Failure modes 
- **Truncated descriptions:** Adzuna only gives short description snippets in search results, not the full job post. Because of that, the skill counts and percentages are really lower bounds—if a skill is mentioned at the bottom of a long JD, we miss it.
- **No applicant supply data:** Adzuna tells us how many jobs are open, not how many candidates are applying. So the hiring outlook (Favourable, Competitive, Hard to fill) is really just a demand-side proxy, not true market tightness.
- **Non-random sample:** Even after raising the cap to 250 postings, Adzuna returns top-ranked results rather than a random sample, and the total count is a loose keyword match.
- **Thin salary disclosure in some places:** In markets like India, very few listings disclose pay (like 4 out of 39 in Bangalore), so the median salary confidence drops to Low and can still wobble if a couple of outliers sneak in.
- **In-memory state:** The checkpointer and preference store live in memory, so restarting the server wipes saved country prefs and thread history.

## What's next
With more time, I would swap the in-memory checkpointer for SQLite or Postgres so threads and user preferences actually persist across restarts. I'd also pull full job description pages (where allowed) or mix sort orders (by date and relevance) so skill extraction and medians are less biased. Finally, saving weekly snapshots would let us compute real hiring trends over time instead of guessing from a single day's snapshot.
