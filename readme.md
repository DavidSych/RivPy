# RivPy: a Python Solver for River Poker

RivPy is a counterfactual regret minimization based solver written in (mostly) pure Python.
Specifically, it implements the CFR ([Zinkevich2007](https://poker.cs.ualberta.ca/publications/NIPS07-cfr.pdf)) and 
CFR+ ([Tammelin2014](https://arxiv.org/pdf/1407.5042.pdf)) algorithms for solving the river endgame of no-limit Texas Hold'em Poker.
It combines ease of use with high performance - being orders of magnitude faster than other OpenSpiel solvers.

## Installation

RivPy was developed and tested on Python 3.10, but should work on any Python 3.6+ version. 
It requires `numpy>=1.23` and `cython>=0.29.36` to be installed. 
To verify your installation, run the tests located in `./tests`. 
Several example also use `matplotlib>=3.7` for plotting, but it is not required for the core functionality.

## Usage

Several example use cases are provided in the `examples` folder.
The most basic usage is to approximate the Nash equilibrium of a game:

```python3 exmples/cfr_plus.py```

RivPy also supports fixing strategy in certain public nodes and solving for the rest.
The API allows you to do it simply only in the root of the game tree.
For example, we can fix the strategy in the root to uniform and solve for the rest of the game:

```python3 examples/cfr_plus_fixed.py```

## Benchmarks

RivPy sacrifices some performance by being written in Python, leveraging `numpy` for speed.
It also utilizes a c++ backend for hand strength evaluation, see https://github.com/tangentforks/TwoPlusTwoHandEvaluator.
For example, RivPy can perform 1,000 CFR+ iterations on a game tree with ~40k private nodes in ~5 seconds on a 12 core CPU running at 4.5GHz (AMD Ryzen 5 6600HS).
To access the performance on different hardware, you can run the benchmark script by:

```python3 examples/multi_threaded_performance.py```

Note that RivPy does not use the linear-complexity poker-specific terminal evaluation (see below), but rather the general purpose quadratic evaluation.
This is because the linear evaluation ends up being slower when implemented in Python thanks to its overhead.
Moreover, the quadratic evaluation in `numpy` allows for vectorization, achieving high saturation of the CPU and better performance.

### Terminal Evaluation

In poker, the terminal evaluation is the most expensive part of the algorithm.
However, from the complexity point of view, significant speedups can be achieved by using a linear-complexity evaluation, as opposed to the quadratic one.
This is done by ordering the hands by their strength and performing a single pass over the hands.
In this way, one can compute the probability of winning for each hand in linear time in the number of hands.
However, performing such computation in Python is very slow, as the overhead of the language is significant.

## License

This project is licensed under the Apache 2.0 License.
See the [LICENSE](LICENSE) file for details.
