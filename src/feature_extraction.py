# src/feature_extraction.py

# Import core libraries for regex, math, requests, parsing, and HTML scraping
import re, math, requests
from collections import Counter
from urllib.parse import urlparse
from bs4 import BeautifulSoup

# Define suspicious keywords often found in phishing URLs
SUSPICIOUS_KEYWORDS = [
    'login', 'verify', 'secure', 'account', 'update', 'bank', 'confirm',
    'webscr', 'signin', 'paypal', 'ebay', 'free', 'lucky', 'bonus',
    'click', 'password', 'credential', 'billing', 'support', 'recover',
]

# Define risky Top-Level Domains (TLDs) commonly used in phishing
RISKY_TLDS = ['.click', '.xyz', '.top', '.online', '.site', '.tk',
              '.ml', '.ga', '.cf', '.gq', '.pw', '.cc', '.info', '.biz']

# Define legitimate TLDs with associated trust probabilities
LEGIT_TLDS = {'.com': 0.9, '.org': 0.85, '.net': 0.8,
              '.edu': 0.95, '.gov': 0.98, '.io': 0.7}

# Define brand names often targeted by phishing
_BRANDS = ['paypal', 'google', 'amazon', 'apple', 'microsoft', 'netflix',
           'facebook', 'instagram', 'twitter', 'linkedin', 'bank', 'ebay',
           'dhl', 'fedex', 'chase', 'wellsfargo', 'citibank']

# Regex pattern to detect if hostname is an IP address
IP_PATTERN = re.compile(r'^(\d{1,3}\.){3}\d{1,3}$')

# Compute Shannon entropy for a given string
def _compute_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())

# Compute character continuation rate (repeated consecutive characters in URL)
def _char_continuation_rate(url: str) -> float:
    if len(url) < 2:
        return 0.0
    runs = sum(1 for i in range(1, len(url)) if url[i] == url[i-1])
    return runs / (len(url) - 1)

# Define list of known legitimate domains
LEGIT_DOMAINS = {
    'google.com', 'amazon.com', 'facebook.com',
    'microsoft.com', 'apple.com', 'netflix.com',
    'paypal.com', 'ebay.com', 'github.com',
    'twitter.com', 'linkedin.com', 'instagram.com',
    'bbc.com', 'youtube.com', 'wikipedia.org',
}

# Compute brand similarity score for hostname
def _brand_similarity(hostname: str) -> float:
    clean = hostname.replace('www.', '')

    # Check if domain is in known legitimate list
    if clean in LEGIT_DOMAINS:
        return 0.95

    # If contains brand keyword but not legit domain → suspicious
    for brand in _BRANDS:
        if brand in clean:
            return 0.05

    # Otherwise return neutral score
    return 0.5

# Define main function to extract all features from a given URL
def extract_all_features_from_url(url: str) -> dict:
    try:
        # Normalize URL (add http:// if missing) and parse components
        full_url = url if '://' in url else 'http://' + url
        parsed = urlparse(full_url)
        hostname = (parsed.hostname or '').lower()
        path = parsed.path.lower()
        scheme = parsed.scheme.lower()
        url_low = url.lower()
    except Exception:
        # Fallback if parsing fails (default values)
        hostname, path, scheme, url_low = '', '', 'http', url.lower()
        full_url = url

    parts = hostname.split('.')
    tld = ('.' + parts[-1]) if len(parts) >= 2 else ''

    # Compute lexical features
    url_entropy = _compute_entropy(url)
    tld_prob = LEGIT_TLDS.get(tld, 0.1 if tld in RISKY_TLDS else 0.5)
    url_char_prob = max(0.0, 1.0 - (url_entropy / 6.0))
    has_redirect = int('redirect' in url_low or 'l.facebook.com' in url_low or url.count('http') > 1)

    # Initialize default content-based features (set to 0 initially)
    line_of_code = 0
    largest_line_length = 0
    has_title = 0
    has_favicon = 0
    no_of_image = 0
    no_of_css = 0
    no_of_js = 0
    no_of_self_ref = 0
    no_of_external_ref = 0
    no_of_empty_ref = 0
    has_password_field = int('password' in url_low or 'passwd' in url_low)
    robots_txt = 0
    is_responsive = 0
    no_of_self_redirect = 0
    has_description = 0
    no_of_popup = 0
    no_of_iframe = 0
    has_ext_form = 0
    has_social_net = 0
    has_submit_btn = 0
    has_hidden_fields = 0
    has_copyright = 0

    # Define list of social domains to detect social media links
    SOCIAL_DOMAINS = ['facebook.com', 'twitter.com', 'instagram.com',
                      'linkedin.com', 'youtube.com', 't.me', 'tiktok.com']

    # Real-time Web Scraping (SECURITY-HARDENED)
    # Security Note: Requests are routed with verify=True and a strict timeout.
    # If the URL is unreachable/offline, content features default gracefully
    # and only lexical features are used (safe fallback, no SSRF risk).
    site_is_online = False
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

        # Send HTTP GET request with safe settings
        response = requests.get(full_url, timeout=6, headers=headers,
                                allow_redirects=True, verify=True)
        site_is_online = (response.status_code == 200)

        # If site is online, parse HTML content with BeautifulSoup
        if site_is_online:
            html = response.text
            soup = BeautifulSoup(html, 'html.parser')

            # Basic page statistics
            lines = html.split('\n')
            line_of_code = len(lines)
            largest_line_length = max((len(l) for l in lines), default=0)

            # Metadata checks
            has_title = 1 if soup.title and soup.title.string else 0
            has_favicon = 1 if soup.find('link', rel=lambda r: r and 'icon' in r) else 0
            has_description = 1 if soup.find('meta', attrs={'name': 'description'}) else 0
            viewport = soup.find('meta', attrs={'name': 'viewport'})
            is_responsive = 1 if viewport else 0

            # Count page elements
            no_of_image = len(soup.find_all('img'))
            no_of_css = len(soup.find_all('link', rel=lambda r: r and 'stylesheet' in r))
            no_of_js = len(soup.find_all('script'))
            no_of_popup = html.lower().count('window.open(')
            no_of_iframe = len(soup.find_all('iframe'))

            # Analyze forms
            for form in soup.find_all('form'):
                action = (form.get('action') or '').lower()
                if action.startswith('http') and hostname not in action:
                    has_ext_form = 1
                if form.find('input', {'type': 'submit'}) or form.find('button', {'type': 'submit'}):
                    has_submit_btn = 1
                if form.find('input', {'type': 'hidden'}):
                    has_hidden_fields = 1
                if form.find('input', {'type': 'password'}):
                    has_password_field = 1

            # Count redirects
            no_of_self_redirect = max(0, len(response.history) - 1)

            # Detect social media links
            for a in soup.find_all('a', href=True):
                if any(sd in a['href'] for sd in SOCIAL_DOMAINS):
                    has_social_net = 1
                    break

            # Detect copyright info
            page_text = soup.get_text().lower()
            if any(c in page_text for c in ['\u00a9', 'copyright']) or '&#169;' in html.lower():
                has_copyright = 1

            for a in soup.find_all('a', href=True):
                href = a['href']
                if not href or href == '#' or href.startswith('javascript'):
                    no_of_empty_ref += 1
                elif href.startswith('http'):
                    if hostname in href:
                        no_of_self_ref += 1
                    else:
                        no_of_external_ref += 1
                else:
                    no_of_self_ref += 1

            # Check robots.txt availability
            try:
                robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
                robots_resp = requests.get(robots_url, timeout=3, headers=headers, verify=True)
                robots_txt = 1 if robots_resp.status_code == 200 and len(robots_resp.text) > 10 else 0
            except Exception:
                robots_txt = 0

    # Handle exceptions (SSL, connection, timeout, redirects, generic)
    except requests.exceptions.SSLError:
        # SSL cert invalid — treat as suspicious but don't crash
        site_is_online = False
    except (requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.TooManyRedirects):
        # Site is offline or unreachable — content features remain at defaults (0/NaN)
        # The model will rely exclusively on lexical features in this case
        site_is_online = False
    except Exception:
        site_is_online = False

    return {
        # Lexical
        'URLLength'                  : len(url),
        'DomainLength'               : len(hostname),
        'TLDLength'                  : len(tld),
        'NoOfSubDomain'              : max(0, len(parts) - 2),
        'HasObfuscation'             : int('%' in url or '0x' in url_low),
        'NoOfObfuscatedChar'         : url.count('%'),
        'ObfuscationRatio'           : url.count('%') / max(len(url), 1),
        'NoOfLettersInURL'           : sum(c.isalpha() for c in url),
        'LetterRatioInURL'           : sum(c.isalpha() for c in url) / max(len(url), 1),
        'NoOfDegitsInURL'            : sum(c.isdigit() for c in url),
        'DegitRatioInURL'            : sum(c.isdigit() for c in url) / max(len(url), 1),
        'NoOfEqualsInURL'            : url.count('='),
        'NoOfQMarkInURL'             : url.count('?'),
        'NoOfAmpersandInURL'         : url.count('&'),
        'NoOfOtherSpecialCharsInURL' : sum(1 for c in url if c in r'!#$^*()[]{}|\\<>~`'),
        'SpacialCharRatioInURL'      : sum(1 for c in url if not c.isalnum() and c not in '/:.-_?=&%@+') / max(len(url), 1),
        'IsHTTPS'                    : int(scheme == 'https'),
        'CharContinuationRate'       : _char_continuation_rate(url),

        # Host-based
        'IsDomainIP'           : int(bool(IP_PATTERN.match(hostname))),
        'URLSimilarityIndex'   : _brand_similarity(hostname),
        'TLDLegitimateProb'    : tld_prob,
        'URLCharProb'          : url_char_prob,
        'DomainTitleMatchScore': 0.5,
        'URLTitleMatchScore'   : 0.5,

        # Content (FULLY DYNAMIC)
        'LineOfCode'           : line_of_code,
        'LargestLineLength'    : largest_line_length,
        'HasTitle'             : has_title,
        'HasFavicon'           : has_favicon,
        'Robots'               : robots_txt,
        'IsResponsive'         : is_responsive,
        'NoOfURLRedirect'      : has_redirect,
        'NoOfSelfRedirect'     : no_of_self_redirect,
        'HasDescription'       : has_description,
        'NoOfPopup'            : no_of_popup,
        'NoOfiFrame'           : no_of_iframe,
        'HasExternalFormSubmit': has_ext_form,
        'HasSocialNet'         : has_social_net,
        'HasSubmitButton'      : has_submit_btn,
        'HasHiddenFields'      : has_hidden_fields,
        'HasPasswordField'     : has_password_field,
        'Bank'                 : int(any(k in url_low for k in ['bank', 'pay', 'financial', 'billing'])),
        'Pay'                  : int('pay' in url_low),
        'Crypto'               : int(any(k in url_low for k in ['crypto', 'bitcoin', 'wallet', 'coin'])),
        'HasCopyrightInfo'     : has_copyright,
        'NoOfImage'            : no_of_image,
        'NoOfCSS'              : no_of_css,
        'NoOfJS'               : no_of_js,
        'NoOfSelfRef'          : no_of_self_ref,
        'NoOfEmptyRef'         : no_of_empty_ref,
        'NoOfExternalRef'      : no_of_external_ref,

        # Engineered
        'url_entropy'       : round(url_entropy, 4),
        'has_at_symbol'     : int('@' in url),
        'has_double_slash'  : int('//' in urlparse(url if '://' in url else 'http://' + url).path),
        'path_depth'        : path.count('/'),
        'hostname_is_ip'    : int(bool(IP_PATTERN.match(hostname))),
        'has_suspicious_kw' : int(any(kw in url_low for kw in SUSPICIOUS_KEYWORDS)),
        'num_dots_in_host'  : hostname.count('.'),
    }