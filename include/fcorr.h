#ifndef FCORR_H
#define FCORR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* OpenMP thread control */
int32_t fc_set_omp_threads(int32_t num_threads);
int32_t fc_get_omp_threads(void);

/* Upstream quirk toggle (0 = parity default, 1 = fix quirks) */
void fc_set_fix_upstream_quirks(int32_t flag);
int32_t fc_get_fix_upstream_quirks(void);

/* Coordinate and patch utilities */
void fc_generate_xyz(int64_t n, const double *ra, const double *dec,
                     const double *r, int32_t has_r,
                     double *x, double *y, double *z);

void fc_quick_assign(const double *cen, int32_t npatch, int32_t has_z,
                     int64_t n, const double *x, const double *y, const double *z,
                     int64_t *patches);

void fc_select_patch(int32_t patch, const double *cen, int32_t npatch, int32_t has_z,
                     int64_t n, const double *x, const double *y, const double *z,
                     int64_t *use_out);

/* Field lifecycle & inspection (returns handle >= 1, or < 0 on error) */
int32_t fc_field_create(int32_t dtype, int32_t coord, int64_t nobj,
                        const double *x, const double *y, const double *z, int32_t has_z,
                        const double *d1, const double *d2, int32_t has_d1, int32_t has_d2,
                        const double *w, const double *wpos, int32_t has_wpos,
                        double minsize, double maxsize, int32_t sm, int64_t seed,
                        int32_t brute, int32_t mintop, int32_t maxtop);

int32_t fc_field_free(int32_t handle);
int64_t fc_field_get_nobj(int32_t handle);
double  fc_field_get_size(int32_t handle);
int64_t fc_field_get_ntoplevel(int32_t handle);

int32_t fc_field_get_tree_stats(int32_t handle, int64_t *nnodes_out, int64_t *ntop_out,
                                int64_t *top_n, double *top_size,
                                double *top_x, double *top_y, double *top_z,
                                int64_t max_top_out);

/* Near queries */
int64_t fc_field_count_near(int32_t handle, double x, double y, double z, double sep);
int32_t fc_field_get_near(int32_t handle, double x, double y, double z, double sep,
                          int64_t *indices, int64_t n);

/* KMeans */
int32_t fc_field_kmeans_init_tree(int32_t handle, double *cen, int32_t npatch, int64_t seed);
int32_t fc_field_kmeans_init_rand(int32_t handle, double *cen, int32_t npatch, int64_t seed);
int32_t fc_field_kmeans_init_kmpp(int32_t handle, double *cen, int32_t npatch, int64_t seed);
int32_t fc_field_kmeans_run(int32_t handle, double *cen, int32_t npatch,
                            int32_t max_iter, double tol, int32_t alt);
int32_t fc_field_kmeans_assign(int32_t handle, const double *cen, int32_t npatch,
                               int64_t *patches, int64_t n);

/* 2-point correlations */
int32_t fc_corr2_process_auto(int32_t dtype, int32_t bin_type,
                              double minsep, double maxsep, int32_t nbins, double binsize,
                              double b, double a,
                              double minrpar, double maxrpar,
                              double xp, double yp, double zp,
                              int32_t field_handle, int32_t metric, int32_t quick,
                              double *xi0, double *xi1, double *xi2, double *xi3,
                              double *meanr, double *meanlogr, double *weight, double *npairs);

int32_t fc_corr2_process_cross(int32_t dtype1, int32_t dtype2, int32_t bin_type,
                               double minsep, double maxsep, int32_t nbins, double binsize,
                               double b, double a,
                               double minrpar, double maxrpar,
                               double xp, double yp, double zp,
                               int32_t field1_handle, int32_t field2_handle,
                               int32_t metric, int32_t quick,
                               double *xi0, double *xi1, double *xi2, double *xi3,
                               double *meanr, double *meanlogr, double *weight, double *npairs);

int32_t fc_corr2_trivially_zero(int32_t bin_type, double minsep, double maxsep, int32_t nbins,
                                double binsize, double b, double a,
                                double minrpar, double maxrpar,
                                double xp, double yp, double zp,
                                int32_t metric, int32_t coord,
                                double x1, double y1, double z1, double s1,
                                double x2, double y2, double z2, double s2);

int64_t fc_corr2_sample_pairs(int32_t dtype1, int32_t dtype2, int32_t bin_type,
                              double minsep, double maxsep, int32_t nbins, double binsize,
                              double b, double a,
                              double minrpar, double maxrpar,
                              double xp, double yp, double zp,
                              int32_t field1_handle, int32_t field2_handle,
                              double samp_minsep, double samp_maxsep,
                              int32_t metric, int64_t seed,
                              int64_t *i1, int64_t *i2, double *sep, int64_t n);

/* GPU backend telemetry (returns zeros in CPU-only builds) */
void fc_gpu_reset_stats(void);
void fc_gpu_get_stats(int64_t *peak_vram_bytes, double *max_slice_ms,
                      int64_t *total_slices, int64_t *gpu_calls);

/* 3-point multipole k-clamp diagnostics (Quirk #6) */
int64_t fc_get_mp_k_clamp_count(void);
void fc_reset_mp_k_clamp_count(void);

/* 3-point correlations */
int32_t fc_corr3_process_auto(int32_t dtype, int32_t bin_type,
                              double minsep, double maxsep, int32_t nbins, double binsize,
                              double b, double a,
                              double minu, double maxu, int32_t nubins, double ubinsize, double bu,
                              double minv, double maxv, int32_t nvbins, double vbinsize, double bv,
                              double minrpar, double maxrpar,
                              double xp, double yp, double zp,
                              int32_t field_handle, int32_t metric, int32_t quick,
                              double *zeta0, double *zeta1, double *zeta2, double *zeta3,
                              double *zeta4, double *zeta5, double *zeta6, double *zeta7,
                              double *meand1, double *meanlogd1,
                              double *meand2, double *meanlogd2,
                              double *meand3, double *meanlogd3,
                              double *meanu, double *meanv,
                              double *weight, double *weight_im, double *ntri);

int32_t fc_corr3_process_cross12(int32_t dtype1, int32_t dtype2, int32_t dtype3, int32_t bin_type,
                                 double minsep, double maxsep, int32_t nbins, double binsize,
                                 double b, double a,
                                 double minu, double maxu, int32_t nubins, double ubinsize, double bu,
                                 double minv, double maxv, int32_t nvbins, double vbinsize, double bv,
                                 double minrpar, double maxrpar,
                                 double xp, double yp, double zp,
                                 int32_t f1_handle, int32_t f2_handle,
                                 int32_t ordered, int32_t metric, int32_t quick,
                                 double *zeta0, double *zeta1, double *zeta2, double *zeta3,
                                 double *zeta4, double *zeta5, double *zeta6, double *zeta7,
                                 double *meand1, double *meanlogd1,
                                 double *meand2, double *meanlogd2,
                                 double *meand3, double *meanlogd3,
                                 double *meanu, double *meanv,
                                 double *weight, double *weight_im, double *ntri);

int32_t fc_corr3_process_cross21(int32_t dtype1, int32_t dtype2, int32_t dtype3, int32_t bin_type,
                                 double minsep, double maxsep, int32_t nbins, double binsize,
                                 double b, double a,
                                 double minu, double maxu, int32_t nubins, double ubinsize, double bu,
                                 double minv, double maxv, int32_t nvbins, double vbinsize, double bv,
                                 double minrpar, double maxrpar,
                                 double xp, double yp, double zp,
                                 int32_t f1_handle, int32_t f2_handle,
                                 int32_t ordered, int32_t metric, int32_t quick,
                                 double *zeta0, double *zeta1, double *zeta2, double *zeta3,
                                 double *zeta4, double *zeta5, double *zeta6, double *zeta7,
                                 double *meand1, double *meanlogd1,
                                 double *meand2, double *meanlogd2,
                                 double *meand3, double *meanlogd3,
                                 double *meanu, double *meanv,
                                 double *weight, double *weight_im, double *ntri);

int32_t fc_corr3_process_cross(int32_t dtype1, int32_t dtype2, int32_t dtype3, int32_t bin_type,
                               double minsep, double maxsep, int32_t nbins, double binsize,
                               double b, double a,
                               double minu, double maxu, int32_t nubins, double ubinsize, double bu,
                               double minv, double maxv, int32_t nvbins, double vbinsize, double bv,
                               double minrpar, double maxrpar,
                               double xp, double yp, double zp,
                               int32_t f1_handle, int32_t f2_handle, int32_t f3_handle,
                               int32_t ordered, int32_t metric, int32_t quick,
                               double *zeta0, double *zeta1, double *zeta2, double *zeta3,
                               double *zeta4, double *zeta5, double *zeta6, double *zeta7,
                               double *meand1, double *meanlogd1,
                               double *meand2, double *meanlogd2,
                               double *meand3, double *meanlogd3,
                               double *meanu, double *meanv,
                               double *weight, double *weight_im, double *ntri);

int32_t fc_corr3_trivially_zero(int32_t bin_type,
                                double minsep, double maxsep, int32_t nbins, double binsize,
                                double b, double a,
                                double minu, double maxu, int32_t nubins, double ubinsize, double bu,
                                double minv, double maxv, int32_t nvbins, double vbinsize, double bv,
                                double minrpar, double maxrpar,
                                double xp, double yp, double zp,
                                int32_t metric, int32_t coord,
                                double x1, double y1, double z1, double s1,
                                double x2, double y2, double z2, double s2,
                                double x3, double y3, double z3, double s3,
                                int32_t ordered, int32_t p13);

#ifdef __cplusplus
}
#endif

#endif /* FCORR_H */
