"""
Quick Confluence API diagnostic.
Tests authentication + CQL search strategies independently.
"""
import requests
import sys
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://confluence.trimble.tools"
PAGE_ID = "978620660"
QUERY = "Dev Support Process"

def main():
    print("=" * 60)
    print("Confluence API Diagnostic")
    print("=" * 60)

    print("\nChoose auth method:")
    print("  1. Full Cookie String")
    print("  2. Personal Access Token")
    choice = input("Enter 1 or 2: ").strip()

    s = requests.Session()
    s.headers.update({"Accept": "application/json"})

    if choice == "2":
        token = input("Enter PAT: ").strip()
        s.headers.update({"Authorization": f"Bearer {token}"})
    else:
        cookie = input("Paste full cookie string: ").strip()
        s.headers.update({"Cookie": cookie})

    print("\n--- Test 1: Authentication (GET /rest/api/user/current) ---")
    try:
        r = s.get(f"{BASE_URL}/rest/api/user/current", verify=False, timeout=15)
        print(f"  Status: {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            print(f"  User: {data.get('displayName', '?')} ({data.get('username', '?')})")
        else:
            print(f"  Response: {r.text[:300]}")
            print("\n  AUTH FAILED. Get fresh cookies from browser (F12 > Network).")
            return
    except Exception as e:
        print(f"  ERROR: {e}")
        return

    print(f"\n--- Test 2: Direct page fetch (ID={PAGE_ID}) ---")
    try:
        r = s.get(
            f"{BASE_URL}/rest/api/content/{PAGE_ID}",
            params={"expand": "body.storage,metadata.labels"},
            verify=False, timeout=15,
        )
        print(f"  Status: {r.status_code}")
        if r.status_code == 200:
            page = r.json()
            print(f"  Title: {page.get('title', '?')}")
            body = page.get("body", {}).get("storage", {}).get("value", "")
            print(f"  Body length: {len(body)} chars")
        else:
            print(f"  Response: {r.text[:300]}")
    except Exception as e:
        print(f"  ERROR: {e}")

    strategies = [
        ("Exact title", f'type=page AND title="{QUERY}"'),
        ("Fuzzy title", f'type=page AND title~"{QUERY}"'),
        ("Text search", f'type=page AND text~"{QUERY}"'),
        ("Space-scoped exact", f'space="DAEA" AND type=page AND title="{QUERY}"'),
        ("Space-scoped fuzzy", f'space="DAEA" AND type=page AND title~"{QUERY}"'),
        ("Keyword OR", 'type=page AND (title~Dev OR title~Support OR title~Process)'),
    ]

    for i, (name, cql) in enumerate(strategies, start=3):
        print(f"\n--- Test {i}: CQL - {name} ---")
        print(f"  CQL: {cql}")
        try:
            r = s.get(
                f"{BASE_URL}/rest/api/content/search",
                params={"cql": cql, "limit": 5},
                verify=False, timeout=30,
            )
            print(f"  Status: {r.status_code}")
            if r.status_code == 200:
                results = r.json().get("results", [])
                print(f"  Results: {len(results)}")
                for p in results[:3]:
                    print(f"    [{p.get('id')}] {p.get('title', '?')}")
            else:
                print(f"  Response: {r.text[:300]}")
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "=" * 60)
    print("Diagnostic complete.")

if __name__ == "__main__":
    main()
