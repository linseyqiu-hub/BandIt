// Runs on CloudFront's computers for every request, before they look for a copy.
function handler(event) {
  var request = event.request;
  var host = request.headers.host.value;

  // www.essay-buddy.me/about -> essay-buddy.me/about
  // The API only answers pages from the name without www.
  if (host.startsWith('www.')) {
    return {
      statusCode: 301,
      statusDescription: 'Moved Permanently',
      headers: { location: { value: 'https://' + host.slice(4) + request.uri } },
    };
  }

  // "/", "/about" and "/privacy" are not files: React shows them, and React
  // starts from index.html. Real files have a dot: /favicon.svg
  if (!request.uri.includes('.')) request.uri = '/index.html';

  return request;
}
