# Upstream contract

**Binding.** What upstream guarantees, what it does not, and the joins that
silently return wrong answers.

## Read-only discipline

This repo attaches upstream stores **READ_ONLY** and never writes to them. If a
number upstream is wrong it is fixed upstream, with a test — never patched here.
Removing a `read_only=True` is never acceptable.

## What upstream guarantees

| Guarantee | Evidence | Where it can break |
| --- | --- | --- |
| | | |

## Joins that silently return wrong answers

<The specific traps. E.g. "joining on date alone spans two contract months and
double-counts; you must join on (date, symbol)". Name each one, say what the
wrong answer looks like, and say what the right join is.>

## What upstream does NOT promise

<So nobody builds on an accident.>
