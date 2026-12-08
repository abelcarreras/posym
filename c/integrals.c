#include <Python.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(ENABLE_OPENMP)
#include <omp.h>
#endif

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

// Support functions
int dim3to1(int n1, int n2, int n3, int dim);
double ExpIntegralC(int n, double a, double b);

//static double FrequencyEvaluation(double Delta, double  Coefficients[], int m, double xms);
static PyObject* ExpIntegralSimple(PyObject* self, PyObject *arg, PyObject *keywords);
static PyObject* ExpIntegral(PyObject* self, PyObject *arg, PyObject *keywords);
static PyObject* PolyProduct(PyObject* self, PyObject *arg, PyObject *keywords);
static PyObject* GaussianIntegral(PyObject* self, PyObject *arg, PyObject *keywords);
static PyObject* GaussianIntegral2(PyObject* self, PyObject *arg, PyObject *keywords);
static PyObject* FunctionOverlap(PyObject* self, PyObject *arg, PyObject *keywords);
static PyObject* PrimitiveOverlapMatrix(PyObject* self, PyObject *arg, PyObject *keywords);


//  Python Interface
static char function_docstring_1[] =
    "integrate_exponential_simple(n, a)\n\n Solve integrals type: x^n exp(-ax^2)";
static char function_docstring_2[] =
    "integrate_exponential(n, a, b)\n\n Solve integrals type: x^n exp(-(ax^2+bx))";
static char function_docstring_3[] =
    "product_poly_coeff(poly_coeff, poly_coeff2, max_lim=None)\n\n Do product of two polynomials";
static char function_docstring_4[] =
    "gaussian_integral(poly_coeff, )\n\n Solve gaussian integral x^n y^m z^l exp(-a(r-R)^2)";
static char function_docstring_5[] =
    "_function_overlap(set_a, coef_a, set_b, coef_b, matrix)\n\n"
    " Overlap <f_a | M f_b> of two linear combinations of Gaussian primitives,\n"
    " where M f_b is f_b transformed by the orthogonal 3x3 matrix M.\n"
    " Each set is a tuple (alpha, prefactor, center, offset, exponents, coefficients)\n"
    " as built by posym.basis._pack_primitives. Private API.";
static char function_docstring_6[] =
    "_primitive_overlap_matrix(set_a, set_b, matrix)\n\n"
    " Matrix S[a, b] = <g_a | M g_b> between the primitives of two sets.\n"
    " Same set format as _function_overlap. Private API.";


static PyMethodDef extension_funcs[] = {
    {"integrate_exponential_simple",  (PyCFunction)ExpIntegralSimple, METH_VARARGS|METH_KEYWORDS, function_docstring_1},
    {"integrate_exponential",  (PyCFunction)ExpIntegral, METH_VARARGS|METH_KEYWORDS, function_docstring_2},
    {"product_poly_coeff",  (PyCFunction)PolyProduct, METH_VARARGS|METH_KEYWORDS, function_docstring_3},
    {"gaussian_integral",  (PyCFunction)GaussianIntegral, METH_VARARGS|METH_KEYWORDS, function_docstring_4},
    {"gaussian_integral_2",  (PyCFunction)GaussianIntegral2, METH_VARARGS|METH_KEYWORDS, function_docstring_4},
    {"_function_overlap",  (PyCFunction)FunctionOverlap, METH_VARARGS|METH_KEYWORDS, function_docstring_5},
    {"_primitive_overlap_matrix",  (PyCFunction)PrimitiveOverlapMatrix, METH_VARARGS|METH_KEYWORDS, function_docstring_6},

    {NULL, NULL, 0, NULL}
};


#if PY_MAJOR_VERSION >= 3
static struct PyModuleDef moduledef = {
  PyModuleDef_HEAD_INIT,
  "integrals",
  "integrals module",
  -1,
  extension_funcs,
  NULL,
  NULL,
  NULL,
  NULL,
};
#endif


static PyObject *moduleinit(void)
{
  PyObject *m;

#if PY_MAJOR_VERSION >= 3
    m = PyModule_Create(&moduledef);
#else
    m = Py_InitModule3("integrals",
        extension_funcs, "integrals module");
#endif

  return m;
}

#if PY_MAJOR_VERSION < 3
    PyMODINIT_FUNC
    initintegrals(void)
    {
        import_array();
        moduleinit();
    }
#else
    PyMODINIT_FUNC
    PyInit_integrals(void)
    {
        import_array();
        return moduleinit();
    }

#endif

static int fact(int n)
{
    if (n == 0){
        return 1;
    }else{
        return(n * fact(n-1));
    }
}

static int nCr(int n, int r)
{
    return fact(n) / (fact(r) * fact(n - r));
}

static PyObject* ExpIntegralSimple(PyObject* self, PyObject *arg, PyObject *keywords)
{

    int n;
    double a;
    double PI = acos(-1.0);
    double b = 0.0;

    //  Interface with Python
    static char *kwlist[] = {"n", "a", NULL};
    if (!PyArg_ParseTupleAndKeywords(arg, keywords, "id", kwlist, &n, &a))  return NULL;

    if (n == 0) {
        double integral = sqrt(PI/a)*exp(pow(b, 2)/(4.0*a));
        return Py_BuildValue("d", integral);
    }

    if (n == 1) {
        double integral = sqrt(PI)/(2.0*pow(a, 3.0/2))*b*exp(pow(b, 2)/(4.0*a));
        return Py_BuildValue("d", integral);
    }

    double factor = 0.0;

    for (int k = 0; k < n/2+1; k++)
    {
        factor += nCr(n, 2*k)*pow(b/(2.0*a), n-2*k) * fact(2*k)/(pow(2, 2*k)*fact(k)*pow(a,k));
    }

    double integral =  factor * sqrt(PI/a)*exp(pow(b,2)/(4*a));

    return Py_BuildValue("d", integral);
}


double ExpIntegralC(int n, double a, double b)
{

    double integral;
    double PI = acos(-1.0);


    if (n == 0) {
        integral = sqrt(PI/a)*exp(pow(b, 2)/(4.0*a));
        return integral;
    }

    if (n == 1) {
        integral = sqrt(PI)/(2.0*pow(a, 3.0/2))*b*exp(pow(b, 2)/(4.0*a));
        return integral;
    }

    double factor = 0.0;

    for (int k = 0; k < n/2+1; k++)
    {
        factor += nCr(n, 2*k)*pow(b/(2.0*a), n-2*k) * fact(2*k)/(pow(2, 2*k)*fact(k)*pow(a,k));
    }

    integral =  factor * sqrt(PI/a)*exp(pow(b,2)/(4*a));

    return integral;
}


static PyObject* ExpIntegral(PyObject* self, PyObject *arg, PyObject *keywords)
{

    int n;
    double a, b;
    // double integral;
    // double PI = acos(-1.0);

    // Interface with Python
    static char *kwlist[] = {"n", "a", "b", NULL};
    if (!PyArg_ParseTupleAndKeywords(arg, keywords, "idd", kwlist, &n, &a, &b))  return NULL;

    // Create new numpy array for storing result
    return Py_BuildValue("d", ExpIntegralC(n, a, b));

}

int dim3to1(int n1, int n2, int n3, int dim)
{
    return n1*dim*dim + n2*dim + n3;
}

static PyObject* PolyProduct(PyObject* self, PyObject *arg, PyObject *keywords)
{

    int maxLim;


    //  Interface with Python poly_coeff
    PyObject *polyCoeff_obj, *polyCoeff2_obj, *maxLim_obj;
    maxLim_obj = Py_None;

    static char *kwlist[] = {"polyCoeff", "polyCoeff2", "max_lim", NULL};
    if (!PyArg_ParseTupleAndKeywords(arg, keywords, "OO|O", kwlist, &polyCoeff_obj, &polyCoeff2_obj, &maxLim_obj))  return NULL;

    PyObject *polyCoeffArray = PyArray_FROM_OTF(polyCoeff_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    PyObject *polyCoeff2Array = PyArray_FROM_OTF(polyCoeff2_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);

    if (polyCoeffArray == NULL || polyCoeff2Array == NULL ) {
        Py_XDECREF(polyCoeffArray);
        Py_XDECREF(polyCoeff2Array);
        return NULL;
    }

    double *polyCoeff    = (double*)PyArray_DATA((PyArrayObject *)polyCoeffArray);
    double *polyCoeff2   = (double*)PyArray_DATA((PyArrayObject *)polyCoeff2Array);

    npy_intp  maxLim1 = PyArray_DIM((PyArrayObject *)polyCoeffArray, 0);
    npy_intp  maxLim2 = PyArray_DIM((PyArrayObject *)polyCoeff2Array, 0);

    if (maxLim_obj == Py_None){
        maxLim = maxLim1 + maxLim2;
    }
    else{
        maxLim = (int) PyLong_AsLong(maxLim_obj);
    }

    //Create new numpy array for storing result
    PyArrayObject *polyCoeffArray_object;

    npy_intp dims[]={maxLim, maxLim, maxLim};
    polyCoeffArray_object=(PyArrayObject *) PyArray_SimpleNew(3, dims, NPY_DOUBLE);
    double *polyCoeffProd  = (double*)PyArray_DATA(polyCoeffArray_object);

    for (int i = 0; i < pow(maxLim, 3); i++) polyCoeffProd[i] = 0.0;

    for (int i = 0; i < maxLim1; i++)
    {
        for (int j = 0; j < maxLim1; j++)
        {
            for (int k = 0; k < maxLim1; k++)
            {
                for (int i2 = 0; i2 < maxLim2; i2++)
                {
                    for (int j2 = 0; j2 < maxLim2; j2++)
                    {
                        for (int k2 = 0; k2 < maxLim2; k2++)
                        {
                            if (i + i2 < maxLim && j + j2 < maxLim && k + k2 < maxLim)
                            {
                            polyCoeffProd[dim3to1(i + i2, j + j2, k + k2, maxLim)] += polyCoeff[dim3to1(i, j, k, maxLim1)] * polyCoeff2[dim3to1(i2, j2, k2, maxLim2)];
                            }
                        }
                    }
                }

            }
        }
    }


    // Free python memory
    Py_DECREF(polyCoeffArray);
    Py_DECREF(polyCoeff2Array);

    return(PyArray_Return(polyCoeffArray_object));

}


static PyObject* GaussianIntegral(PyObject* self, PyObject *arg, PyObject *keywords)
{

    //  Interface with Python
    PyObject *polyCoeff_obj, *center_obj;
    double alpha;

    static char *kwlist[] = {"alpha", "center", "poly_coeff", NULL};
    if (!PyArg_ParseTupleAndKeywords(arg, keywords, "dOO", kwlist, &alpha, &center_obj, &polyCoeff_obj))  return NULL;

    PyObject *polyCoeffArray = PyArray_FROM_OTF(polyCoeff_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    PyObject *centerArray = PyArray_FROM_OTF(center_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);

    if (polyCoeffArray == NULL || centerArray == NULL ) {
        Py_XDECREF(polyCoeffArray);
        Py_XDECREF(centerArray);
        return NULL;
    }

    double *polyCoeff = (double*)PyArray_DATA((PyArrayObject *)polyCoeffArray);
    double *center   = (double*)PyArray_DATA((PyArrayObject *)centerArray);

    npy_intp maxLim = PyArray_DIM((PyArrayObject *)polyCoeffArray, 0);

    // Dot product center
    double dot_center = 0.0;
    for (int i = 0; i < 3; i++) {
        dot_center += center[i] * center[i];
    }

    double pre_exponential = exp(-alpha * dot_center);

    double integral = 0.0;
//    omp_get_max_threads(4);
//    # pragma omp parallel for reduction(+:integral) default(shared)
    for (int i = 0; i < maxLim; i++) {
        for (int j = 0; j < maxLim; j++) {
            for (int k = 0; k < maxLim; k++) {
                //printf("coef: %f\n", polyCoeff[dim3to1(i, j, k, maxLim)]);
                integral += polyCoeff[dim3to1(i, j, k, maxLim)] *
                    ExpIntegralC(i, alpha, 2*alpha*center[0]) *
                    ExpIntegralC(j, alpha, 2*alpha*center[1]) *
                    ExpIntegralC(k, alpha, 2*alpha*center[2]);
            }
        }
    }

    // Free python memory
    Py_DECREF(polyCoeffArray);
    Py_DECREF(centerArray);

    return Py_BuildValue("d", integral * pre_exponential);
}

struct expContainer {
    double prefactor, exponent;
};


struct expContainer ExpIntegralPartial(int n, double a, double b)
{

    double PI = acos(-1.0);

    struct expContainer integral;

    if (n == 0) {
        integral.prefactor = sqrt(PI/a);
        integral.exponent = b*b/(4.0*a);
        return integral;
    }

    if (n == 1) {
        integral.prefactor = sqrt(PI)/(2.0*pow(a, 3.0/2.0))*b;
        integral.exponent = b*b/(4.0*a);

        return integral;
    }

    double factor = 0.0;

    for (int k = 0; k < n/2+1; k++){
        factor += nCr(n, 2*k)*pow(b/(2.0*a), n-2*k) * fact(2*k)/(pow(2, 2*k)*fact(k)*pow(a,k));
    }

    integral.prefactor = factor * sqrt(PI/a);
    integral.exponent = pow(b,2)/(4*a);
    return integral;
}

int getMinFomList(double *list, int n){
    double min = list[0];
    int index = 0;

    for (int i=1; i<n; i++){
        if (list[i] < min){
            index = i;
            min = list[i];
        }
    }

    return index;

}

static PyObject* GaussianIntegral2(PyObject* self, PyObject *arg, PyObject *keywords)
{

    //  Interface with Python
    PyObject *polyCoeff_obj, *center_obj;
    double alpha;

    static char *kwlist[] = {"alpha", "center", "poly_coeff", NULL};
    if (!PyArg_ParseTupleAndKeywords(arg, keywords, "dOO", kwlist, &alpha, &center_obj, &polyCoeff_obj))  return NULL;

    PyObject *polyCoeffArray = PyArray_FROM_OTF(polyCoeff_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    PyObject *centerArray = PyArray_FROM_OTF(center_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);

    if (polyCoeffArray == NULL || centerArray == NULL ) {
        Py_XDECREF(polyCoeffArray);
        Py_XDECREF(centerArray);
        return NULL;
    }

    double *polyCoeff    = (double*)PyArray_DATA((PyArrayObject *)polyCoeffArray);
    double *center   = (double*)PyArray_DATA((PyArrayObject *)centerArray);

    npy_intp maxLim = PyArray_DIM((PyArrayObject *)polyCoeffArray, 0);
    int n;

    struct expContainer intX, intY, intZ;
    // Dot product center
    double dot_center = 0.0;
    for (int i = 0; i < 3; i++) {
        dot_center += center[i] * center[i];
    }

    double generalExponent = -alpha * dot_center;

    //double integral = 0.0;
    int totalDim = maxLim*maxLim*maxLim;
//    omp_get_max_threads(4);
//    # pragma omp parallel for reduction(+:integral) default(shared)
    double * expList = (double*) malloc(totalDim * sizeof(double));
    double * preExpList = (double*) malloc(totalDim * sizeof(double));
    for (int i = 0; i < maxLim; i++) {
        for (int j = 0; j < maxLim; j++) {
            for (int k = 0; k < maxLim; k++) {
                n = i*maxLim*maxLim + j * maxLim + k;
                intX = ExpIntegralPartial(i, alpha, 2*alpha*center[0]);
                intY = ExpIntegralPartial(j, alpha, 2*alpha*center[1]);
                intZ = ExpIntegralPartial(k, alpha, 2*alpha*center[2]);
                expList[n] = intX.exponent + intY.exponent + intZ.exponent;
                preExpList[n] = polyCoeff[dim3to1(i, j, k, maxLim)] * intX.prefactor * intY.prefactor * intZ.prefactor;
            }
        }
    }

    int lowIndex = getMinFomList(expList, totalDim);
    double commonExp = expList[lowIndex];
    for (int i = 0; i < totalDim; i++) {
        expList[i] -= commonExp;
    }

    double preExponential = 0.0;
    for (int i = 0; i < totalDim; i++) {
        preExponential += preExpList[i]*exp(expList[i]);
    }

    // Free python memory
    Py_DECREF(polyCoeffArray);
    Py_DECREF(centerArray);
    free(expList);
    free(preExpList);

    return Py_BuildValue("d", preExponential * exp(commonExp + generalExponent));
}


/* ------------------------------------------------------------------------
 * Overlaps between Gaussian primitives after an orthogonal transformation
 *
 * A primitive is  pref * P(r) * exp(-alpha |r - C|^2), where P is a
 * polynomial in the absolute coordinates (x, y, z), stored as a sparse
 * list of monomials x^i y^j z^k with their coefficients (the non-zero
 * entries of PrimitiveGaussian.poly_coeff).
 *
 * The transformed primitive (M g)(r) = g(M^T r) has the polynomial
 * P(M^T r) and the centre M C, as in
 * PrimitiveGaussian.apply_linear_transformation.
 *
 * The overlap of two primitives uses the Gaussian product theorem and
 * the 1-D moments  M_n = int x^n exp(-p (x - P)^2) dx, obtained by the
 * recursion  M_n = P M_{n-1} + (n - 1) / (2p) M_{n-2}.
 * ------------------------------------------------------------------------ */

#define MAX_AXIS_DEGREE 31
#define MAX_MOMENT (2 * MAX_AXIS_DEGREE + 1)

static const double PI_VALUE = 3.14159265358979323846;

typedef struct {
    npy_intp n;            /* number of primitives */
    npy_intp n_terms;      /* total number of monomials */
    double *alpha;         /* n */
    double *pref;          /* n */
    double *center;        /* 3n */
    npy_int64 *offset;     /* n + 1, monomials of primitive i: offset[i] .. offset[i+1]-1 */
    int *exps;             /* 3 * n_terms */
    double *coef;          /* n_terms */
    int *maxdeg;           /* 3n, largest exponent of each axis */
    PyObject *refs[6];     /* numpy arrays owned by the set (input sets) */
    int owns_memory;       /* 1 if the arrays were allocated with malloc */
} PrimSet;


static void primset_init(PrimSet *s)
{
    memset(s, 0, sizeof(PrimSet));
}


static void primset_release(PrimSet *s)
{
    for (int i = 0; i < 6; i++) Py_XDECREF(s->refs[i]);
    if (s->owns_memory) {
        free(s->alpha);
        free(s->pref);
        free(s->center);
        free(s->offset);
        free(s->exps);
        free(s->coef);
    }
    free(s->maxdeg);
    primset_init(s);
}


static int primset_compute_maxdeg(PrimSet *s)
{
    s->maxdeg = (int*) calloc(3 * (s->n > 0 ? s->n : 1), sizeof(int));
    if (s->maxdeg == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    for (npy_intp i = 0; i < s->n; i++) {
        for (npy_int64 t = s->offset[i]; t < s->offset[i+1]; t++) {
            for (int d = 0; d < 3; d++) {
                int e = s->exps[3*t + d];
                if (e < 0 || e > MAX_AXIS_DEGREE) {
                    PyErr_Format(PyExc_ValueError,
                                 "polynomial exponent %d out of the supported range [0, %d]",
                                 e, MAX_AXIS_DEGREE);
                    return -1;
                }
                if (e > s->maxdeg[3*i + d]) s->maxdeg[3*i + d] = e;
            }
        }
    }
    return 0;
}


/* Read a set (alpha, prefactor, center, offset, exponents, coefficients) */
static int primset_from_tuple(PyObject *tuple, PrimSet *s)
{
    static const int types[6] = {NPY_DOUBLE, NPY_DOUBLE, NPY_DOUBLE, NPY_INT64, NPY_INT, NPY_DOUBLE};

    primset_init(s);
    if (!PyTuple_Check(tuple) || PyTuple_Size(tuple) != 6) {
        PyErr_SetString(PyExc_TypeError,
                        "a primitive set must be a tuple (alpha, prefactor, center, offset, exponents, coefficients)");
        return -1;
    }
    for (int i = 0; i < 6; i++) {
        s->refs[i] = PyArray_FROM_OTF(PyTuple_GetItem(tuple, i), types[i], NPY_ARRAY_IN_ARRAY);
        if (s->refs[i] == NULL) return -1;
    }

    s->n = PyArray_SIZE((PyArrayObject *)s->refs[0]);
    s->alpha  = (double*) PyArray_DATA((PyArrayObject *)s->refs[0]);
    s->pref   = (double*) PyArray_DATA((PyArrayObject *)s->refs[1]);
    s->center = (double*) PyArray_DATA((PyArrayObject *)s->refs[2]);
    s->offset = (npy_int64*) PyArray_DATA((PyArrayObject *)s->refs[3]);
    s->exps   = (int*) PyArray_DATA((PyArrayObject *)s->refs[4]);
    s->coef   = (double*) PyArray_DATA((PyArrayObject *)s->refs[5]);

    if (PyArray_SIZE((PyArrayObject *)s->refs[1]) != s->n ||
        PyArray_SIZE((PyArrayObject *)s->refs[2]) != 3 * s->n ||
        PyArray_SIZE((PyArrayObject *)s->refs[3]) != s->n + 1) {
        PyErr_SetString(PyExc_ValueError, "inconsistent sizes in primitive set");
        return -1;
    }
    if (s->offset[0] != 0) {
        PyErr_SetString(PyExc_ValueError, "primitive set offsets must start at 0");
        return -1;
    }
    for (npy_intp i = 0; i < s->n; i++) {
        if (s->offset[i+1] < s->offset[i]) {
            PyErr_SetString(PyExc_ValueError, "primitive set offsets must be non-decreasing");
            return -1;
        }
    }
    s->n_terms = (npy_intp) s->offset[s->n];
    if (PyArray_SIZE((PyArrayObject *)s->refs[4]) != 3 * s->n_terms ||
        PyArray_SIZE((PyArrayObject *)s->refs[5]) != s->n_terms) {
        PyErr_SetString(PyExc_ValueError, "inconsistent number of monomials in primitive set");
        return -1;
    }
    return primset_compute_maxdeg(s);
}


/* out = a * b for dense polynomial cubes of dimension m (total degrees da, db, da + db < m) */
static void poly_mul_dense(const double *a, int da, const double *b, int db, double *out, int m)
{
    size_t cube = (size_t) m * m * m;
    for (size_t t = 0; t < cube; t++) out[t] = 0.0;

    for (int i = 0; i <= da; i++) {
        for (int j = 0; j <= da - i; j++) {
            for (int k = 0; k <= da - i - j; k++) {
                double va = a[((size_t) i*m + j)*m + k];
                if (va == 0.0) continue;
                for (int i2 = 0; i2 <= db; i2++) {
                    for (int j2 = 0; j2 <= db - i2; j2++) {
                        for (int k2 = 0; k2 <= db - i2 - j2; k2++) {
                            double vb = b[((size_t) i2*m + j2)*m + k2];
                            if (vb == 0.0) continue;
                            out[((size_t) (i+i2)*m + (j+j2))*m + (k+k2)] += va * vb;
                        }
                    }
                }
            }
        }
    }
}


/* out = in transformed by the 3x3 matrix M (row-major): P(r) -> P(M^T r), C -> M C */
static int primset_transform(const PrimSet *in, const double *M, PrimSet *out)
{
    int D = 0;
    for (npy_intp t = 0; t < in->n_terms; t++) {
        int d = in->exps[3*t] + in->exps[3*t+1] + in->exps[3*t+2];
        if (d > D) D = d;
    }
    if (D > MAX_AXIS_DEGREE) {
        PyErr_Format(PyExc_ValueError, "polynomial degree %d is larger than the supported %d", D, MAX_AXIS_DEGREE);
        return -1;
    }
    int m = D + 1;
    size_t cube = (size_t) m * m * m;

    /* capacity: number of monomials of total degree <= d_i for every primitive */
    npy_intp capacity = 0;
    for (npy_intp i = 0; i < in->n; i++) {
        int d = 0;
        for (npy_int64 t = in->offset[i]; t < in->offset[i+1]; t++) {
            int dt = in->exps[3*t] + in->exps[3*t+1] + in->exps[3*t+2];
            if (dt > d) d = dt;
        }
        if (in->offset[i+1] > in->offset[i]) capacity += (npy_intp) (d+1)*(d+2)*(d+3)/6;
    }

    primset_init(out);
    out->owns_memory = 1;
    out->n = in->n;
    out->alpha  = (double*) malloc((in->n > 0 ? in->n : 1) * sizeof(double));
    out->pref   = (double*) malloc((in->n > 0 ? in->n : 1) * sizeof(double));
    out->center = (double*) malloc(3 * (in->n > 0 ? in->n : 1) * sizeof(double));
    out->offset = (npy_int64*) malloc((in->n + 1) * sizeof(npy_int64));
    out->exps   = (int*) malloc(3 * (capacity > 0 ? capacity : 1) * sizeof(int));
    out->coef   = (double*) malloc((capacity > 0 ? capacity : 1) * sizeof(double));

    double *powers = (double*) calloc(3 * (size_t) m * cube, sizeof(double)); /* [axis][exponent][cube] */
    double **images = (double**) calloc(cube, sizeof(double*));            /* image of x^i y^j z^k */
    double *linear = (double*) calloc(cube, sizeof(double));
    double *tmp = (double*) calloc(cube, sizeof(double));
    double *poly = (double*) calloc(cube, sizeof(double));

    int status = -1;
    if (!out->alpha || !out->pref || !out->center || !out->offset || !out->exps || !out->coef ||
        !powers || !images || !linear || !tmp || !poly) {
        PyErr_NoMemory();
        goto cleanup;
    }

    /* powers of the three linear forms x_l -> sum_r M[r][l] r */
    for (int l = 0; l < 3; l++) {
        double *p0 = powers + ((size_t) l*m) * cube;
        p0[0] = 1.0;
        if (m > 1) {
            for (size_t t = 0; t < cube; t++) linear[t] = 0.0;
            linear[(size_t) 1*m*m] = M[0*3 + l];  /* x */
            linear[(size_t) 1*m] = M[1*3 + l];    /* y */
            linear[1] = M[2*3 + l];               /* z */
            for (int e = 1; e <= D; e++) {
                poly_mul_dense(powers + ((size_t) l*m + e - 1) * cube, e - 1, linear, 1,
                               powers + ((size_t) l*m + e) * cube, m);
            }
        }
    }

    npy_intp n_out = 0;
    out->offset[0] = 0;
    for (npy_intp i = 0; i < in->n; i++) {
        out->alpha[i] = in->alpha[i];
        out->pref[i] = in->pref[i];
        for (int r = 0; r < 3; r++) {
            out->center[3*i + r] = M[3*r + 0] * in->center[3*i + 0] +
                                   M[3*r + 1] * in->center[3*i + 1] +
                                   M[3*r + 2] * in->center[3*i + 2];
        }

        int d = 0;
        for (size_t t = 0; t < cube; t++) poly[t] = 0.0;
        for (npy_int64 t = in->offset[i]; t < in->offset[i+1]; t++) {
            int e0 = in->exps[3*t], e1 = in->exps[3*t+1], e2 = in->exps[3*t+2];
            size_t key = ((size_t) e0*m + e1)*m + e2;
            if (e0 + e1 + e2 > d) d = e0 + e1 + e2;
            if (images[key] == NULL) {
                images[key] = (double*) malloc(cube * sizeof(double));
                if (images[key] == NULL) {
                    PyErr_NoMemory();
                    goto cleanup;
                }
                poly_mul_dense(powers + ((size_t) 0*m + e0) * cube, e0,
                               powers + ((size_t) 1*m + e1) * cube, e1, tmp, m);
                poly_mul_dense(tmp, e0 + e1, powers + ((size_t) 2*m + e2) * cube, e2, images[key], m);
            }
            double c = in->coef[t];
            const double *img = images[key];
            for (size_t u = 0; u < cube; u++) poly[u] += c * img[u];
        }

        for (int a = 0; a <= d; a++) {
            for (int b = 0; b <= d - a; b++) {
                for (int c = 0; c <= d - a - b; c++) {
                    double v = poly[((size_t) a*m + b)*m + c];
                    if (v == 0.0) continue;
                    out->exps[3*n_out] = a;
                    out->exps[3*n_out + 1] = b;
                    out->exps[3*n_out + 2] = c;
                    out->coef[n_out] = v;
                    n_out++;
                }
            }
        }
        out->offset[i+1] = n_out;
    }
    out->n_terms = n_out;
    status = primset_compute_maxdeg(out);

cleanup:
    if (images != NULL) {
        for (size_t t = 0; t < cube; t++) free(images[t]);
    }
    free(images);
    free(powers);
    free(linear);
    free(tmp);
    free(poly);
    return status;
}


/* <g_a | g_b> for primitive a of set A and primitive b of set B */
static double pair_overlap(const PrimSet *A, npy_intp a, const PrimSet *B, npy_intp b)
{
    double al = A->alpha[a], be = B->alpha[b];
    double p = al + be;
    const double *ca = A->center + 3*a;
    const double *cb = B->center + 3*b;

    double r2 = 0.0, P[3];
    for (int d = 0; d < 3; d++) {
        double dx = ca[d] - cb[d];
        r2 += dx * dx;
        P[d] = (al * ca[d] + be * cb[d]) / p;
    }

    double K = exp(-al * be / p * r2);
    if (K == 0.0) return 0.0;

    double mom[3][MAX_MOMENT];
    double m0 = sqrt(PI_VALUE / p);
    double half = 0.5 / p;
    for (int d = 0; d < 3; d++) {
        int n = A->maxdeg[3*a + d] + B->maxdeg[3*b + d];
        mom[d][0] = m0;
        if (n >= 1) mom[d][1] = P[d] * m0;
        for (int k = 2; k <= n; k++) mom[d][k] = P[d] * mom[d][k-1] + (k - 1) * half * mom[d][k-2];
    }

    double sum = 0.0;
    for (npy_int64 ta = A->offset[a]; ta < A->offset[a+1]; ta++) {
        const int *ea = A->exps + 3*ta;
        double partial = 0.0;
        for (npy_int64 tb = B->offset[b]; tb < B->offset[b+1]; tb++) {
            const int *eb = B->exps + 3*tb;
            partial += B->coef[tb] * mom[0][ea[0] + eb[0]] * mom[1][ea[1] + eb[1]] * mom[2][ea[2] + eb[2]];
        }
        sum += A->coef[ta] * partial;
    }

    return A->pref[a] * B->pref[b] * K * sum;
}


static int read_matrix(PyObject *matrix_obj, double M[9])
{
    PyObject *array = PyArray_FROM_OTF(matrix_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (array == NULL) return -1;
    if (PyArray_SIZE((PyArrayObject *)array) != 9) {
        Py_DECREF(array);
        PyErr_SetString(PyExc_ValueError, "the transformation matrix must be 3x3");
        return -1;
    }
    memcpy(M, PyArray_DATA((PyArrayObject *)array), 9 * sizeof(double));
    Py_DECREF(array);
    return 0;
}


static PyObject* FunctionOverlap(PyObject* self, PyObject *arg, PyObject *keywords)
{
    PyObject *setA_obj, *coefA_obj, *setB_obj, *coefB_obj, *matrix_obj;
    static char *kwlist[] = {"set_a", "coef_a", "set_b", "coef_b", "matrix", NULL};
    if (!PyArg_ParseTupleAndKeywords(arg, keywords, "OOOOO", kwlist,
                                     &setA_obj, &coefA_obj, &setB_obj, &coefB_obj, &matrix_obj)) return NULL;

    PrimSet A, B, Bt;
    PyObject *coefA_array = NULL, *coefB_array = NULL, *result = NULL;
    double M[9];
    primset_init(&A);
    primset_init(&B);
    primset_init(&Bt);

    if (read_matrix(matrix_obj, M) < 0) goto cleanup;
    if (primset_from_tuple(setA_obj, &A) < 0) goto cleanup;
    if (primset_from_tuple(setB_obj, &B) < 0) goto cleanup;

    coefA_array = PyArray_FROM_OTF(coefA_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    coefB_array = PyArray_FROM_OTF(coefB_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if (coefA_array == NULL || coefB_array == NULL) goto cleanup;
    if (PyArray_SIZE((PyArrayObject *)coefA_array) != A.n || PyArray_SIZE((PyArrayObject *)coefB_array) != B.n) {
        PyErr_SetString(PyExc_ValueError, "the number of coefficients does not match the number of primitives");
        goto cleanup;
    }
    const double *coefA = (double*) PyArray_DATA((PyArrayObject *)coefA_array);
    const double *coefB = (double*) PyArray_DATA((PyArrayObject *)coefB_array);

    if (primset_transform(&B, M, &Bt) < 0) goto cleanup;

    double total = 0.0;
    npy_intp nA = A.n, nB = Bt.n;

    Py_BEGIN_ALLOW_THREADS
#if defined(ENABLE_OPENMP)
    #pragma omp parallel for reduction(+:total) schedule(dynamic, 8)
#endif
    for (npy_intp a = 0; a < nA; a++) {
        if (coefA[a] == 0.0) continue;
        double row = 0.0;
        for (npy_intp b = 0; b < nB; b++) {
            if (coefB[b] == 0.0) continue;
            row += coefB[b] * pair_overlap(&A, a, &Bt, b);
        }
        total += coefA[a] * row;
    }
    Py_END_ALLOW_THREADS

    result = PyFloat_FromDouble(total);

cleanup:
    Py_XDECREF(coefA_array);
    Py_XDECREF(coefB_array);
    primset_release(&A);
    primset_release(&B);
    primset_release(&Bt);
    return result;
}


static PyObject* PrimitiveOverlapMatrix(PyObject* self, PyObject *arg, PyObject *keywords)
{
    PyObject *setA_obj, *setB_obj, *matrix_obj;
    static char *kwlist[] = {"set_a", "set_b", "matrix", NULL};
    if (!PyArg_ParseTupleAndKeywords(arg, keywords, "OOO", kwlist, &setA_obj, &setB_obj, &matrix_obj)) return NULL;

    PrimSet A, B, Bt;
    PyArrayObject *result = NULL;
    double M[9];
    primset_init(&A);
    primset_init(&B);
    primset_init(&Bt);

    if (read_matrix(matrix_obj, M) < 0) goto cleanup;
    if (primset_from_tuple(setA_obj, &A) < 0) goto cleanup;
    if (primset_from_tuple(setB_obj, &B) < 0) goto cleanup;
    if (primset_transform(&B, M, &Bt) < 0) goto cleanup;

    npy_intp dims[2] = {A.n, Bt.n};
    result = (PyArrayObject *) PyArray_SimpleNew(2, dims, NPY_DOUBLE);
    if (result == NULL) goto cleanup;
    double *S = (double*) PyArray_DATA(result);
    npy_intp nA = A.n, nB = Bt.n;

    Py_BEGIN_ALLOW_THREADS
#if defined(ENABLE_OPENMP)
    #pragma omp parallel for schedule(dynamic, 4)
#endif
    for (npy_intp a = 0; a < nA; a++) {
        for (npy_intp b = 0; b < nB; b++) {
            S[a*nB + b] = pair_overlap(&A, a, &Bt, b);
        }
    }
    Py_END_ALLOW_THREADS

cleanup:
    primset_release(&A);
    primset_release(&B);
    primset_release(&Bt);
    return (PyObject *) result;
}
