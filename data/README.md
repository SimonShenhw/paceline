# data/

Raw and derived data — both subdirs are gitignored.

## raw/

Drop FIT files here, one ride per file.

## processed/

What the scripts write: plots in `figures/`, and posterior samples or rotation plans as `.npz` files.

Don't commit any of this. CI fixtures live next to the tests they support.
