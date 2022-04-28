## Class Preg

Gaussian process. Contains all necessary parameters for doing Gaussian process
    regression and intermediary results that can be used to speed up processing. A GP
    object is instantiated as follows::

        gp = Preg(logger, covariance, degree, hyperparameters)

    The first parameter is a logging object that must be an instance of logging.Logger
    from the standard logging module. All console output is fed to this logger.

    Currently, the following covariances are available:

    * 'ihp': inhomogenous polynomial kernel
    * 'sp': summed polynomial kernel
    * 'ap': adaptive polynomial kernel

    The degree must be > 1 if you use a polynomial kernel.

    The hyperparameters must be a one-dimensional array of size >= 2. The first two
    parameters have a fixed meaning:

    * hyp[0] is the natural logarithm of the signal standard deviation.
    * hyp[1] is the natural logarithm of the noise standard deviation.
    * hyp[2]-hyp[degree + 2] are the natural logarithms of the weight factors w_i of the
      adaptive polynomial kernel (ap).

    The reason why the log of the parameters are used is that this often leads to a better
    conditioned (and unconstrained) optimization problem than using the raw
    hyperparameters themselves.
    The training outputs must be a one-dimensional array with the same number n of entries
    as in the training inputs.

## __repr__()

returns a printable representation of the GP object such that it is possible to
        create this object.