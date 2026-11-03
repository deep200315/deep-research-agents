import type { ResearchEvent } from "../api.ts";
import { describeEvent } from "../live.ts";

export function EventTimeline({ events }: { events: readonly ResearchEvent[] }) {
  return (
    <section className="panel">
      <h2 className="panel-title">
        Event timeline <span className="panel-count num">{events.length}</span>
      </h2>
      {events.length === 0 ? (
        <p className="muted">No events were saved for this run.</p>
      ) : (
        <div className="scroll-box">
          <table className="table table-compact timeline">
            <thead>
              <tr>
                <th className="num">t</th>
                <th>Event</th>
                <th>Detail</th>
              </tr>
            </thead>
            <tbody>
              {events.map((event, i) => (
                <tr key={i} className={`ev ev-${event.kind}`}>
                  <td className="num">{event.t.toFixed(2)}s</td>
                  <td>
                    <code className="ev-kind">{event.kind}</code>
                  </td>
                  <td className="ev-detail">{describeEvent(event)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
