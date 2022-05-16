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

## Class Logger
   
Logger used for preg. For having exact control over start and stop of logging,
the logger should be initialized as

    with Logger(name, loglevel) as lg:
        : (code where the logger needs to be active)

This avoids that the logger remains active after the script stops. Parameters:

    * name: Logger name (default: 'logger')
    * loglevel: one of the standard log levels of the logging module (default:
      logging.DEBUG or 10)

Warnings are output in yellow, errors in red using the methods warn(message) and
error(message). warn() uses the warning mechanism from the standard warnings module
which are rerouted to the logger. error(message exception) throws an exception after
displaying the message the type of which can be provided as second argument (default:
Exception). Usel level and debug information are displayed using info(message) and
debug(message). All messages can be disabled by setting the loglevel appropriately.

The logger supports additional logging to a file which is started using the method
start_logfile(logfilename) and stopped by stop_logfile(). The number of currently
open logfiles is obtained by calling get_nlogfiles().

## __repr__()

returns a printable representation of the GP object such that it is possible to
create this object.

## set_params()

Standard method for setting the GP object parameters::

        gp.set_params(logger=lg, covtype=ct, degree=deg, hyp=h)

This method is needed by the cross-validation module of scikit-learn for cloning
the GP learner. In accordance with their coding guideline, the method does not
check the parameters for validity. This is only done when the GP is used in amd(),
amsd(), etc.

## get_params()

Standard method for getting GP parameters::

       param_dict = gp.get_params()

returns all GP parameters as a dictionary. This method is needed by the
cross-validation module of scikit-learn for cloning the GP learner. The parameter
'deep' is provided for scikit-learn compatibility, but ignored.

## check_params()

Internal function for checking the validity of all GP parameters. If no valid
logger is provided, i.e. no instance of logging.Logger, an internal mute logger is
allocated. Degree and hyperparameters are converted to float and numpy.float64,
respectively.

## check_data()

Internal function for checking the validity and size compatibility of the provided
data.

## fit()

trains a Gaussian Process predictor for given training inputs and targets::

        gp.fit(X_train, y_train)

The training inputs 'X_train' and outputs 'y_train' are used to internally compute
a covariance matrix based on the set of hyperparameters. Usually, these parameters
are set before by calling ams() or amsd(). The covariance matrix is inverted and
the regression weights computed and stored internally.

The method returns the object (self). This pattern is useful to be able to
implement quick one liners in an IPython session such as::

        y_pred = Preg(covtype='ihp', degree=3, hyp=[1.2, 0.3]).fit(X, y).predict(Xt)

The training inputs have to be provided as rows of a numpy matrix. So, if you have
n D-dimensional vectors, X_train must be an n x D double matrix, and y_train a
n-vector.

## predict()

predicts the mean of the GP for new, previously unseen test inputs::

        mu = predict(test)

returns the predicted means for the test input as a numpy vector. The test input
must be a m x D vector array where the dimensionality of the vectors is the same
as that of the training data vectors. An automatic model selection
has to be run or a fitting to the training data before to get the optimal
hyperparameters. In addition, most of the computationally expensive terms are
precomputed during ams() or amsd() which greatly accelerates the prediction. The
addition parameter 'y' is only included for scikit-learn pipeline compatibility
and ignored.

## ams()

automatic model selection::

        optval = ams(X_ms, y_ms, model_selection, n_iter)

does an automatic model selection by gradient descent in hyperparameter space.
The input and output data 'X_ms' and 'y_ms' do not need to be the same as the
final training data. Usually a smaller set is used to save time.

As objective functions for finding the hyperparameters in the model selection step
we have:

* 'llh': log-likelihood of the training data
* 'gpp': Geissers surrogate predictive probability
* 'loo': Leave-one-out error

When 'loo' is chosen as evaluation criterion, the
derivative w.r.t. the signal standard deviation is always set to 0 (although it is
not 0 in reality) such that it remains constant during minimization. This ensures
better convergence since the 'loo' criterion is invariant under scaling of the
hyperparameters. The resulting signal and noise standard deviations reflect only
the proper signal-to-noise ratio, not the correct absolute values. This means that
the predicted variances in pred_meanvar() can only be determined up to a scale
factor.

The initial value for the hyperparameter is set during initialisation of the GP,
afterwards the initial values are replaced by the optimal parameter set. In
contrast to amsd(), this optimization leaves the degree of the polynomial
untouched, so optimization is only performed for the the hyperparameters. The
argument n_iter gives the maximum number of line searches before the optimization
is stopped. The method returns (self).

## amsd()

automatic model selection  with choice of optimal polynomial degree::

        optval = amsd(X_ms, y_ms, degs, model_selection, n_iter)

does an automatic model selection by gradient descent in hyperparameter space.
The input and output data 'X_ms' and 'y_ms' do not need to be the same as the
final training data. Usually a smaller set is used to save time.

As objective functions for finding the hyperparameters in the model selection step
we have:

* 'llh': log-likelihood of the training data
* 'gpp': Geissers surrogate predictive probability
* 'loo': Leave-one-out error

When 'loo' is chosen as evaluation criterion, the
derivative w.r.t. the signal standard deviation is always set to 0 (although it is
not 0 in reality) such that it remains constant during minimization. This ensures
better convergence since the 'loo' criterion is invariant under scaling of the
hyperparameters. The resulting signal and noise standard deviations reflect only
the proper signal-to-noise ratio, not the correct absolute values. This means that
the predicted variances in pred_meanvar() can only be determined up to a scale
factor.

The initial value for the hyperparameter is set during initialisation of the GP,
afterwards the initial values are replaced by the optimal parameter set. In
contrast to ams(), this optimization chooses also the optimal degree of the
polynomial kernel. As such, it can be only used with a polynomial kernel. The
argument nit gives the maximum number of line searches before the optimization is
stopped. degs is a list of polynomial degree that are to be checked.
The method returns (self).

## gram()

computes the Gram matrix::

        gram(hyp)

takes the training inputs provided during the GP initialization and computes
G_ij = k(x_i, y_i). The hyperparameters hyp are needed for the 'ap'
kernel.

## kernel()

computes the covariance between two vector arrays::

        kxy = kernel(x, y, hyp)

takes the n x D array x and m x D array y as input and computes the n x m matrix
kxy that contains the scalar products between all pairs of vectors in x and y. The
scalar product is chosen according to the covariance type set during
initialization. The vectors in x and y must have the same dimensionality. In
addition a vector of hyperparameters must be provided which is needed for
evaluating the kernel 'ap'.

## cov()

computes the covariance matrix::

        cov(hyp)

takes the Gram matrix G of the GP (must be precomputed) and computes the
covariance matrix according to

        K = vs*G + vn*1

where 1 is identity matrix, vs the signal variance, and vn the noise variance.
vs and vn are computed from the first two hyperparameters. If the resulting
covariance matrix is grossly ill-conditioned, a small ridge is added to improve
the condition number.

## invert_cov()

inverts the covariance matrix::

        invert_cov(modsel)

usually computes the Cholesky inverse of the (precomputed) covariance of the GP.
If this fails, the pseudo inverse is used instead. In case the model selection
method is set to 'llh', the method additionally computes the log of the
determinant which is needed in the log likelihood criterion.

## objective()

evaluate objective function for model selection::

        (f, df, err) = objective(y, hyp, modsel)

returns the value f of the objective function for given set 'hyp' of
hyperparameters, and additionally the set of derivatives df of the objective
function with respect to the hyperparameters. The objective function is either the
log likelihood (llh), Geissers surrogate predictive probability (gpp), or the
leave-one-out error (loo), depending on the setting during initialization. The
analytically computed derivatives df are returned as a vector with the same
dimensionality as hyp. When 'loo' is chosen as evaluation criterion, the
derivative w.r.t. the signal standard deviation is always set to 0 (although it is
not 0 in reality) such that it remains constant during minimization. If anything
goes wrong the error parameter err is set to 1 (currently unused). The method
additionally needs the training outputs 'y' and the model selection method.

## copy()

Copy the trained model from another Preg instance and re-use it
here.

## pred_meanvar()

Computation of the predictive distribution (i.e., predictive mean and variance) of
the output for a new, previously unseen input::

        means, variances = pred_meanvar(test)

returns the predicted means and variances for the test input as a numpy vector.
The test input must be a m x D vector array where the dimensionality of the
vectors is the same as that of the training data vectors. An automatic
model selection or fit() has to be run before to get the optimal hyperparameters.
In addition, most of the computationally expensive terms are precomputed during ams()
or amsd() which greatly accelerates the prediction.

Note that predicted variances should be only computed when hyperparameters were
chosen by either 'llh' or 'gpp'. Optimizing "loo" determines variances only up to
a scale factor!

## preg()

Convenience function combining amsd(), pred_mean() and error reporting::

        (tr_err, te_err) = preg(nit, test, test_target, degs)

first calls amsd() for the array of polynomial degrees 'degs' in case the GP is of
polynomial type, otherwise ams() is called for model selection. Next, predictive
means are computed for the training and test data 'test' using predict(). From
the provided training and test targets (parameter 'test_target') the mean square
error is computed and returned. 'tr_err' is the MSE on the training set, 'te_err'
the MSE on the test set. 'nit' is the maximal number of line searches during
minimization. Clearly, the number of test targets must be the same as that of the
test input vectors.

## volt()

Computation of the explicit nth-order Volterra operator from the implicitly given
polynomial expansion:

        eta = gp.volt(p)

returns the explicit  pth-order Volterra operator coefficients in the form of a tensor,
i.e. if the input is d-dimensional, the tensor of order p is of size d x d x .... p
times ... x d. The coefficient with index i1 i2 ..... id is the weight factor of the
monomial x_i1 * x_i2 * ... * x_id in the discrete Volterra operator.

## minimize()

minimize an objective function using gradient descent::

        (hyp_opt, ni, f0) = minimize(tgt, hyp, modsel, n_iter)

minimizes one of the objective functions 'llh', 'gpp', or 'loo' set in the GP
initialization in hyperparameter space. The starting value for the hyperparameters
is hyp0, the maximum number of line searches is n_iter. The method returns the
optimal hyperparameter set 'hyp_opt', the number of iterations 'ni', and the value
'f0' of the objective function at the found minimum. The training targets 'tgt'
must be provided for computing the objective function.

This code is based on Carl Rasmussen's minimize.m MATLAB script (see copyright
notice in the code) and its Python adaptation by R. Memisevic.