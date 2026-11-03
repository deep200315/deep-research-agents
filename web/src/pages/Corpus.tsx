import { useQuery } from "@tanstack/react-query";
import { corpusQuery, type DocKind, type Publisher } from "../api.ts";
import { SourceLink } from "../components/SourceLink.tsx";
import { Empty, ErrorState, Loading } from "../components/States.tsx";
import { fmtBytes, fmtDate, fmtDateTime, fmtInt, hostOf, shortHash } from "../format.ts";

const PUBLISHER_LABEL: Record<Publisher, string> = { rbi: "RBI", sebi: "SEBI", other: "Other" };
const PUBLISHERS: readonly Publisher[] = ["rbi", "sebi", "other"];

const KIND_LABEL: Record<DocKind, string> = {
  circular: "Circular",
  master_direction: "Master direction",
  master_circular: "Master circular",
  regulation: "Regulation",
  annual_report: "Annual report",
  filing: "Filing",
  other: "Other",
};

export function CorpusPage() {
  const corpus = useQuery(corpusQuery);
  return (
    <>
      <div className="page-head">
        <h1>Corpus</h1>
        <p className="muted">
          Every document the agents can cite, with where and when it was fetched and the SHA-256 of the bytes kept.
        </p>
      </div>
      {corpus.isPending ? (
        <Loading what="corpus" />
      ) : corpus.isError ? (
        <ErrorState error={corpus.error} onRetry={() => void corpus.refetch()} />
      ) : corpus.data.documents.length === 0 ? (
        <Empty title="The corpus is empty">
          <p className="state-detail">Fetch the RBI/SEBI documents listed in data/sources.yaml, then build the indexes:</p>
          <pre className="command">make corpus && make index</pre>
        </Empty>
      ) : (
        <>
          <dl className="stats stats-wide">
            <div className="stat">
              <dt>Documents</dt>
              <dd className="num">{fmtInt(corpus.data.stats.documents)}</dd>
            </div>
            <div className="stat">
              <dt>Chunks</dt>
              <dd className="num">{fmtInt(corpus.data.stats.chunks)}</dd>
            </div>
            <div className="stat">
              <dt>Size</dt>
              <dd className="num">{fmtBytes(corpus.data.stats.bytes)}</dd>
            </div>
            {PUBLISHERS.map((p) => (
              <div key={p} className="stat">
                <dt>{PUBLISHER_LABEL[p]}</dt>
                <dd className="num">{fmtInt(corpus.data.stats.by_publisher[p] ?? 0)}</dd>
              </div>
            ))}
          </dl>
          <div className="table-wrap">
            <table className="table table-compact">
              <thead>
                <tr>
                  <th>Publisher</th>
                  <th>Title</th>
                  <th>Reference</th>
                  <th>Issued</th>
                  <th>Source</th>
                  <th>Fetched</th>
                  <th>SHA-256</th>
                  <th className="num">Size</th>
                </tr>
              </thead>
              <tbody>
                {corpus.data.documents.map((doc) => (
                  <tr key={doc.doc_id}>
                    <td>
                      <span className={`pub pub-${doc.publisher}`}>{PUBLISHER_LABEL[doc.publisher]}</span>
                    </td>
                    <td className="cell-title">
                      {doc.title}
                      <span className="muted small">
                        {" "}
                        {KIND_LABEL[doc.kind]} · <code>{doc.doc_id}</code>
                      </span>
                    </td>
                    <td className="small">{doc.reference ?? "—"}</td>
                    <td className="nowrap num">{fmtDate(doc.issued_on)}</td>
                    <td className={doc.link_allowed ? "nowrap" : "small"}>
                      <SourceLink url={doc.url} linkAllowed={doc.link_allowed}>
                        {doc.link_allowed ? hostOf(doc.url) : doc.url}
                      </SourceLink>
                    </td>
                    <td className="nowrap muted small">{fmtDateTime(doc.fetched_at)}</td>
                    <td>
                      <code className="hash" title={doc.sha256}>
                        {shortHash(doc.sha256)}
                      </code>
                    </td>
                    <td className="num nowrap" title={`${fmtInt(doc.bytes)} bytes, ${fmtInt(doc.text_chars)} characters of text (${doc.content_type})`}>
                      {fmtBytes(doc.bytes)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
