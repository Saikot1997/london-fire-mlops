"""
fire_requests.py
A command-line utility for firing arbitrary HTTP requests to a backend server at a specified rate and duration.
Supports both GET and POST methods, optional payloads, and authentication headers. The tool can target a single
endpoint, multiple endpoints (with round-robin distribution), or discover available endpoints from the backend's
OpenAPI/Swagger specification.
Features:
- Configurable requests per second (RPS) and total duration.
- Supports both GET and POST HTTP methods.
- Optional JSON payload for POST requests.
- Can target a specific endpoint, multiple endpoints, or auto-discover endpoints.
- Supports authorization headers for authenticated APIs.
- Asynchronous request firing for high throughput.
- Per-endpoint and overall statistics reporting (sent, success, fail, success rate).
- Attempts to auto-discover endpoints using OpenAPI/Swagger or fallback endpoints.
Command-line Arguments:
    --url           : Backend base URL (default: http://localhost:8000/)
    --rate          : Requests per second (RPS, default: 10)
    --duration      : Duration to run in seconds (default: 3)
    --method        : HTTP method to use ('GET' or 'POST', overrides random selection)
    --payload       : Optional JSON payload for POST requests
    --endpoint      : Specific endpoint to target (e.g., /hybrid/train)
    --endpoints     : Multiple endpoints to target (space-separated list)
    --auth-header   : Authorization header value (e.g., "Bearer <token>")
Usage Examples:
    python fire_requests.py --url http://localhost:8000/ --rate 5 --duration 10
    python fire_requests.py --endpoint /api/predict --method POST --payload '{"user_id": 123}'
    python fire_requests.py --endpoints /api/train /api/predict --rate 20 --duration 5
    python fire_requests.py --auth-header "Bearer mytoken" --endpoint /secure/data
Dependencies:
    - aiohttp
    - requests
Intended for load testing, smoke testing, or functional validation of HTTP APIs.
Author: Dietmar Hameister
"""

import argparse
import asyncio
import aiohttp
import time
import random
from urllib.parse import urljoin
import requests

DEFAULT_USER_ID = 10000

parser = argparse.ArgumentParser(description="Fire arbitrary requests to a backend at a given rate and duration.")
parser.add_argument(
    '--url',
    type=str,
    default='http://localhost:8000/',
    help='Backend base URL (default: http://localhost:8000/)',
)
parser.add_argument('--rate', type=float, default=10, help='Requests per second (RPS)')
parser.add_argument('--duration', type=float, default=3, help='Duration to run in seconds')
parser.add_argument(
    '--method',
    type=str,
    default=None,
    choices=['GET', 'POST'],
    help='HTTP method to use (overrides random)'
)
parser.add_argument('--payload', type=str, default=None, help='Optional JSON payload for POST requests')
parser.add_argument(
    '--endpoint',
    type=str,
    default=None,
    help='Specific endpoint to target (e.g., /hybrid/train). If not specified, will use random endpoints.'
)
parser.add_argument(
    '--endpoints',
    type=str,
    nargs='+',
    default=None,
    help='Multiple endpoints to target (e.g., /hybrid/train /svd/train /tfidf/train). Will distribute requests evenly across these endpoints.'
)
parser.add_argument(
    '--auth-header',
    type=str,
    default=None,
    help='Authorization header value (e.g., "Bearer your_token_here")'
)

args = parser.parse_args()


# Try to get available endpoints from OpenAPI/Swagger if available
def get_endpoints(base_url):
    endpoints = []
    # Try OpenAPI/Swagger endpoints
    for path in ["/openapi.json", "/swagger.json", "/docs/openapi.json"]:
        try:
            resp = requests.get(urljoin(base_url, path), timeout=3)
            if resp.status_code == 200:
                data = resp.json()
                for ep, methods in data.get("paths", {}).items():
                    for method in methods:
                        endpoints.append((ep, method.upper()))
                return endpoints
        except Exception:
            continue
    # Fallback: try /endpoints or /routes
    for path in ["/endpoints", "/routes"]:
        try:
            resp = requests.get(urljoin(base_url, path), timeout=3)
            if resp.status_code == 200 and isinstance(resp.json(), list):
                for ep in resp.json():
                    if isinstance(ep, dict) and 'path' in ep and 'method' in ep:
                        endpoints.append((ep['path'], ep['method'].upper()))
                    elif isinstance(ep, str):
                        endpoints.append((ep, 'GET'))
                return endpoints
        except Exception:
            continue
    # If all fails, just use root
    return [("/", "GET")]


# Prepare base URL and endpoints
base_url = args.url.rstrip('/') + '/'
end_time = time.time() + args.duration
interval = 1.0 / args.rate if args.rate > 0 else 0

# Use specific endpoint(s) if provided, otherwise get available endpoints
if args.endpoints:
    # Use multiple endpoints provided
    method = args.method.upper() if args.method else 'POST'
    available_endpoints = [(ep, method) for ep in args.endpoints]
    print(f"Using multiple endpoints: {args.endpoints}")
elif args.endpoint:
    # Use single endpoint provided
    method = args.method.upper() if args.method else 'POST'
    available_endpoints = [(args.endpoint, method)]
    print(f"Using single endpoint: {args.endpoint}")
else:
    # Get available endpoints from API
    available_endpoints = get_endpoints(base_url)
    if not available_endpoints:
        available_endpoints = [("/", "GET")]
    print(f"Using discovered endpoints: {[ep[0] for ep in available_endpoints]}")

sent = 0
success = 0
fail = 0
endpoint_stats = {}  # Track stats per endpoint


async def fire_request(session, url, method, payload=None):
    global success, fail, sent, endpoint_stats
    
    # Extract endpoint path for stats
    endpoint_path = url.split('/')[-1] if '/' in url else url
    
    try:
        # Prepare headers
        headers = {'Content-Type': 'application/json'}
        if args.auth_header:
            headers['Authorization'] = args.auth_header
        
        if method == 'GET':
            async with session.get(url, headers=headers) as resp:
                status = resp.status
        else:
            async with session.post(url, data=payload, headers=headers) as resp:
                status = resp.status
        
        # Update stats
        if endpoint_path not in endpoint_stats:
            endpoint_stats[endpoint_path] = {'sent': 0, 'success': 0, 'fail': 0}
        
        endpoint_stats[endpoint_path]['sent'] += 1
        
        if status < 400:
            success += 1
            endpoint_stats[endpoint_path]['success'] += 1
            print(f"✓ {method} {url} - HTTP {status}")
        else:
            fail += 1
            endpoint_stats[endpoint_path]['fail'] += 1
            print(f"✗ {method} {url} - HTTP {status} (FAILED)")
    except Exception as e:
        fail += 1
        if endpoint_path not in endpoint_stats:
            endpoint_stats[endpoint_path] = {'sent': 0, 'success': 0, 'fail': 0}
        endpoint_stats[endpoint_path]['sent'] += 1
        endpoint_stats[endpoint_path]['fail'] += 1
        print(f"✗ {method} {url} - Exception: {e}")
    sent += 1


async def main():
    global sent, success, fail, endpoint_stats
    sent = 0
    success = 0
    fail = 0
    endpoint_stats = {}
    
    async with aiohttp.ClientSession() as session:
        start_time = time.time()
        next_request_time = start_time
        endpoint_index = 0  # For round-robin distribution
        active_tasks = []  # Track active requests
        
        while time.time() < end_time:
            current_time = time.time()
            
            # Clean up completed tasks
            if active_tasks:
                done_tasks = [task for task in active_tasks if task.done()]
                for task in done_tasks:
                    active_tasks.remove(task)
                    try:
                        await task  # Get any exceptions
                    except Exception as e:
                        print(f"Task failed: {e}")
            
            # For rates < 1, we need to space out requests
            if current_time >= next_request_time:
                # Send one request (fire and forget)
                if args.endpoints or args.endpoint:
                    # Use specific endpoint(s) - round robin if multiple
                    ep, method = available_endpoints[endpoint_index % len(available_endpoints)]
                    endpoint_index += 1
                else:
                    # Random endpoint selection
                    ep, method = random.choice(available_endpoints)
                if args.method:
                    method = args.method.upper()
                url = urljoin(base_url, ep.lstrip('/'))
                if '{user_id}' in url:
                    url = url.replace('{user_id}', str(DEFAULT_USER_ID))
                payload = args.payload if (method == 'POST' and args.payload) else '{}'
                
                # Fire the request asynchronously (don't await)
                task = asyncio.create_task(fire_request(session, url, method, payload))
                active_tasks.append(task)
                
                # Calculate next request time
                next_request_time = current_time + (1.0 / args.rate)
            else:
                # Sleep for a short time before checking again
                await asyncio.sleep(0.01)  # Reduced sleep time for better precision
            
            if time.time() - start_time > args.duration:
                break
        
        # Wait for all remaining requests to complete
        if active_tasks:
            print(f"Waiting for {len(active_tasks)} remaining requests to complete...")
            await asyncio.gather(*active_tasks, return_exceptions=True)
    
    print(f"Total - Sent: {sent}, Success: {success}, Fail: {fail}")
    
    # Print per-endpoint statistics
    if endpoint_stats:
        print("\nPer-endpoint statistics:")
        for endpoint, stats in endpoint_stats.items():
            success_rate = (stats['success'] / stats['sent'] * 100) if stats['sent'] > 0 else 0
            print(f"  {endpoint}: Sent: {stats['sent']}, Success: {stats['success']}, Fail: {stats['fail']}, Success Rate: {success_rate:.1f}%")
    
    if args.endpoints:
        print(f"Targeted endpoints: {args.endpoints}")
    elif args.endpoint:
        print(f"Targeted endpoint: {args.endpoint}")

if __name__ == "__main__":
    asyncio.run(main())
