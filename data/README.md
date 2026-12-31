# Real-World Trace Datasets

Place downloaded real-world traces in this directory and run `run_thesis.py --trace`.

## Official Public Sources

1. **Wikimedia / Wikipedia CDN Traces (LRB, NSDI 2020)**
   - Primary repository: https://github.com/sunnyszy/lrb
   - Standardized cache datasets: https://github.com/cacheMon/cache_dataset
   - Expected format (`--format wikimedia`): whitespace- or comma-separated `timestamp url_or_id size_bytes`
   - Run command:
     ```bash
     python -u run_thesis.py --trace data/wikimedia.txt --format wikimedia --cap-pct 10 --max-requests 100000
     ```

2. **MSR Cambridge Block I/O Traces (SNIA IOTTA Trace Set 388)**
   - Official SNIA page: http://iotta.snia.org/traces/388
   - Expected format (`--format msr`): `Timestamp,Hostname,DiskNumber,Type,Offset,Size,ResponseTime`
   - Run command:
     ```bash
     python -u run_thesis.py --trace data/hm_0.csv --format msr --cap-pct 5 --max-requests 100000
     ```

3. **Generic CSV / TSV Traces**
   - Expected format (`--format csv`): `timestamp,key,size` (with header)
   - Run command:
     ```bash
     python -u run_thesis.py --trace data/my_trace.csv --format csv --cap-pct 10
     ```

> **Note:** `sample_wikimedia.txt` and `sample_msr.csv` in this folder are **synthetic format-matching smoke-test traces** (generated locally so you can verify the CLI loader pipeline immediately before downloading large multi-GB real traces).
