"""HARD_LIMIT enforcement with a ledger file that survives restarts.

A call is counted before it is sent, so a crash can never under-count. The ledger is locked with
`flock`, so the API and the CLI can share it.
"""

import fcntl
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

STOP_STATUSES = frozenset({401, 403, 429})


class BudgetExceededError(RuntimeError):
    pass


class ProviderStoppedError(RuntimeError):
    pass


class LedgerEntry(BaseModel):
    at: datetime
    purpose: str
    model: str
    status: int | None = None


class Ledger(BaseModel):
    calls_used: int = 0
    stopped_reason: str | None = None
    entries: list[LedgerEntry] = Field(default_factory=list)


class LedgerStatus(BaseModel):
    hard_limit: int
    calls_used: int
    stopped_reason: str | None


class CallBudget:
    def __init__(self, hard_limit: int, path: Path) -> None:
        self.hard_limit = hard_limit
        self.path = path

    @contextmanager
    def _locked(self) -> Iterator[Ledger]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = (
                Ledger.model_validate(json.loads(self.path.read_text()))
                if self.path.exists()
                else Ledger()
            )
            yield ledger
            self.path.write_text(ledger.model_dump_json(indent=2))

    def ledger(self) -> Ledger:
        """A copy of the ledger as it is now."""
        with self._locked() as ledger:
            return ledger.model_copy(deep=True)

    def status(self) -> LedgerStatus:
        with self._locked() as ledger:
            return LedgerStatus(
                hard_limit=self.hard_limit,
                calls_used=ledger.calls_used,
                stopped_reason=ledger.stopped_reason,
            )

    def reserve(self, purpose: str, model: str) -> int:
        """Take one call from the budget. Returns the entry index to record the status on."""
        with self._locked() as ledger:
            if ledger.stopped_reason:
                raise ProviderStoppedError(
                    f"stopped earlier ({ledger.stopped_reason}); calls used: {ledger.calls_used}"
                )
            if ledger.calls_used >= self.hard_limit:
                raise BudgetExceededError(
                    f"HARD_LIMIT reached: {ledger.calls_used}/{self.hard_limit} real calls used. "
                    "Raise DRA_HARD_LIMIT only after the owner agreed the call count."
                )
            ledger.calls_used += 1
            ledger.entries.append(LedgerEntry(at=datetime.now(UTC), purpose=purpose, model=model))
            return len(ledger.entries) - 1

    def record_status(self, index: int, status: int) -> None:
        with self._locked() as ledger:
            ledger.entries[index].status = status
            if status in STOP_STATUSES:
                ledger.stopped_reason = f"HTTP {status}"
            used = ledger.calls_used
        if status in STOP_STATUSES:
            raise ProviderStoppedError(
                f"provider returned HTTP {status}; stopping. calls used: {used}"
            )
