When building, prefer "make", possibly with a target like

$ make warp-cli

or

$ make pickbrain

run

$ make test

to ensure you don't brack anything.

Inspect README.md for build requirements before attempting to build, and make
sure you are running on a system or in a VM with adequate CPU and memory to
host a large VM build.

When making changes, try to keep things simple, don't add unnecessary new
environment variables, and clean up any unit tests that don't have lasting
value beyond the current development task before committing. Try to keep code
formatting clean, but don't run rustfmt broadly as this may cause merge
conflicts with other branches.
