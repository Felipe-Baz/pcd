/* GEMM MPI instrumentado - Linux. Kernel ikj, A particionada em blocos de linhas.
 * Uso: mpirun -n PROCS gemm_mpi_bench N PROCS REPS [saida.csv]
 * Rank 0 envia B inteira (Bcast) e um bloco de linhas de A a cada processo
 * (Scatterv) e junta C (Gatherv). 1 aquecimento descartado + REPS medicoes.
 *   tempo_s      = comunicacao + calculo (comparavel ao OpenMP), MPI_Wtime
 *   tempo_calc_s = calculo do processo mais lento
 *   cpu_s        = soma do tempo de CPU dos processos (inclui espera ativa)
 *   energia_j    = RAPL do pacote, lido SO pelo rank 0 (o contador vale para todos
 *                  os processos; pressupoe todos na mesma maquina e 1 soquete)
 * Energia: $RAPL_PATH, como no gemm_omp_bench.
 * CSV: as colunas do gemm_omp_bench (threads = processos) + tempo_calc_s
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <mpi.h>

/* tempo de CPU acumulado do processo (todas as threads) */
static double cpu_now (void) {
  struct timespec t;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return t.tv_sec + t.tv_nsec / 1e9;
}

/* ---- energia: contador RAPL do pacote (microjoules, cumulativo) ---- */
static char rapl_energy[512];
static unsigned long long rapl_max = 0;
static int rapl_ok = 0;

static int rapl_ler (unsigned long long *uj) {
  FILE *f = fopen(rapl_energy, "r");
  if (!f) return 0;
  int ok = fscanf(f, "%llu", uj) == 1;
  fclose(f);
  return ok;
}

static void rapl_init (void) {
  const char *dir = getenv("RAPL_PATH");
  if (!dir) dir = "/sys/class/powercap/intel-rapl:0";
  if (dir[0] == '\0') return;                 /* energia desligada de proposito */
  snprintf(rapl_energy, sizeof rapl_energy, "%s/energy_uj", dir);
  char p[600];
  snprintf(p, sizeof p, "%s/max_energy_range_uj", dir);
  FILE *f = fopen(p, "r");
  if (f) { if (fscanf(f, "%llu", &rapl_max) != 1) rapl_max = 0; fclose(f); }
  unsigned long long e;
  rapl_ok = rapl_ler(&e);
  if (!rapl_ok) fprintf(stderr, "[aviso] RAPL ilegivel em %s: energia sera nan\n", rapl_energy);
}

/* diferenca em joules, tratando a volta do contador */
static double rapl_delta_j (unsigned long long e0, unsigned long long e1) {
  unsigned long long d = e1 >= e0 ? e1 - e0 : (rapl_max ? e1 + rapl_max - e0 : 0);
  return d / 1e6;
}

static int validar (int n, const double *C1, const double *C2) {
  size_t i, total = (size_t) n * n;
  for (i = 0; i < total; i++) {
    double d = fabs(C1[i] - C2[i]);
    double m = fmax(fabs(C1[i]), fabs(C2[i]));
    if (d > 1e-9 * (m > 1.0 ? m : 1.0)) {
      fprintf(stderr, "[ERRO] Divergencia no indice %zu: %f vs %f\n", i, C1[i], C2[i]);
      return 0;
    }
  }
  return 1;
}

/* mesmo laco ikj do gemm_omp_bench, restrito a um bloco de linhas */
static void gemm_ikj (int linhas, int n, const double *A, const double *B, double *C) {
  int i, j, k;
  double r;
  for (i = 0; i < linhas * n; i++) {
    C[i] = 0.0;
  }
  for (i = 0; i < linhas; i++) {
    for (k = 0; k < n; k++) {
      r = A[i * n + k];
      for (j = 0; j < n; j++) {
        C[i * n + j] += r * B[k * n + j];
      }
    }
  }
}

static void *alocar (size_t elementos) {
  void *p = malloc((elementos ? elementos : 1) * sizeof(double));
  if (!p) { fprintf(stderr, "Erro de alocacao!\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
  return p;
}

int main (int argc, char *argv[]) {
  MPI_Init(&argc, &argv);
  int rank, procs;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &procs);

  if (argc < 4 || atoi(argv[1]) <= 0 || atoi(argv[2]) != procs) {
    if (rank == 0)
      fprintf(stderr, "Uso: mpirun -n PROCS %s N PROCS REPS [saida.csv] (PROCS = -n)\n", argv[0]);
    MPI_Finalize();
    return 1;
  }
  int n = atoi(argv[1]), reps = atoi(argv[3]);
  const char *saida = argc > 4 ? argv[4] : "resultados_mpi.csv";

  /* contagens em linhas (aceita N que nao e multiplo de P) */
  int *cont = malloc(procs * sizeof(int)), *desl = malloc(procs * sizeof(int));
  if (!cont || !desl) MPI_Abort(MPI_COMM_WORLD, 1);
  for (int p = 0, ini = 0; p < procs; p++) {
    cont[p] = n / procs + (p < n % procs);
    desl[p] = ini;
    ini += cont[p];
  }
  int linhas = cont[rank];
  MPI_Datatype linha;
  MPI_Type_contiguous(n, MPI_DOUBLE, &linha);
  MPI_Type_commit(&linha);

  size_t total = (size_t) n * n, bloco = (size_t) linhas * n, i;
  double *A = NULL, *C = NULL, *R = NULL;
  double *B = alocar(total), *Al = alocar(bloco), *Cl = alocar(bloco);
  FILE *f = NULL;
  if (rank == 0) {
    A = alocar(total); C = alocar(total); R = alocar(total);
    for (i = 0; i < total; i++) {
      A[i] = (double)(i % 100) / 10.0;
      B[i] = (double)((i * 2) % 100) / 10.0;
    }
    gemm_ikj(n, n, A, B, R);  /* referencia sequencial */
    rapl_init();
    f = fopen(saida, "a");
    if (!f) { fprintf(stderr, "Erro ao abrir %s\n", saida); MPI_Abort(MPI_COMM_WORLD, 1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
      fprintf(f, "versao,n,threads,sched,chunk,rep,tempo_s,cpu_s,mflops,util,energia_j,tempo_calc_s\n");
  }
  double flops = 2.0 * n * (double) n * n;

  for (int r = -1; r < reps; r++) {  /* r = -1: aquecimento */
    unsigned long long e0 = 0, e1 = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    int lido = rapl_ok && rapl_ler(&e0);   /* rapl_ok so e verdadeiro no rank 0 */
    double c0 = cpu_now(), w0 = MPI_Wtime();
    MPI_Bcast(B, n, linha, 0, MPI_COMM_WORLD);
    MPI_Scatterv(A, cont, desl, linha, Al, linhas, linha, 0, MPI_COMM_WORLD);
    double k0 = MPI_Wtime();
    gemm_ikj(linhas, n, Al, B, Cl);
    double calc = MPI_Wtime() - k0;
    MPI_Gatherv(Cl, linhas, linha, C, cont, desl, linha, 0, MPI_COMM_WORLD);
    double w = MPI_Wtime() - w0, c = cpu_now() - c0;
    lido = lido && rapl_ler(&e1);

    double calc_max = 0.0, cpu_soma = 0.0;
    MPI_Reduce(&calc, &calc_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&c, &cpu_soma, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0 && r >= 0) {
      char en[32];
      if (lido) snprintf(en, sizeof en, "%.6f", rapl_delta_j(e0, e1)); else snprintf(en, sizeof en, "nan");
      fprintf(f, "ikj,%d,%d,mpi,0,%d,%.6f,%.6f,%.2f,%.4f,%s,%.6f\n",
              n, procs, r, w, cpu_soma, flops / w / 1e6, cpu_soma / w / procs, en, calc_max);
    }
  }

  int ok = 1;
  if (rank == 0) {
    fclose(f);
    ok = validar(n, C, R);
    printf("mpi n=%d procs=%d %s\n", n, procs, ok ? "ok" : "FALHOU");
  }
  MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Type_free(&linha);
  free(A); free(B); free(C); free(R); free(Al); free(Cl); free(cont); free(desl);
  MPI_Finalize();
  return ok ? 0 : 2;
}
