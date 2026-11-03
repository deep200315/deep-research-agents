/**
 * A source URL. Hosts whose terms forbid deep links (RBI) get the URL as plain, selectable text;
 * the server decides which, through `link_allowed`.
 */
export function SourceLink({
  url,
  linkAllowed,
  children,
}: {
  url: string;
  linkAllowed: boolean;
  children: React.ReactNode;
}) {
  if (linkAllowed) {
    return (
      <a href={url} target="_blank" rel="noreferrer" title={url}>
        {children}
      </a>
    );
  }
  return (
    <span className="url-text" title="Shown as text: this site does not permit deep links">
      {children}
    </span>
  );
}
