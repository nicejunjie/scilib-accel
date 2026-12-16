
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>


int check_MPI() {
    char* pmi_rank = getenv("PMI_RANK");
    //char* pmix_rank = getenv("MPIX_RANK");
    char* mvapich_rank = getenv("MV2_COMM_WORLD_RANK");
    char* ompi_rank = getenv("OMPI_COMM_WORLD_RANK");
    //char* slurm_rank = getenv("SLURM_PROCID");

    if (pmi_rank != NULL  || mvapich_rank != NULL || ompi_rank != NULL )
        return 1;
    else
        return 0;
}

int get_MPI_local_rank() {
    char* pmi_rank = getenv("MPI_LOCALRANKID");
    char* mvapich_rank = getenv("MV2_COMM_WORLD_LOCAL_RANK");
    char* ompi_rank = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    if (pmi_rank != NULL)
        return atoi(pmi_rank);
    else if (mvapich_rank != NULL)
        return atoi(mvapich_rank);
    else if (ompi_rank != NULL)
        return atoi(ompi_rank);
    else
        return -1;
}


/* Number of MPI processes on this node (launcher environment); 1 when not under MPI or unknown. */
int get_MPI_local_size() {
    const char *v[] = { "OMPI_COMM_WORLD_LOCAL_SIZE", "MPI_LOCALNRANKS", "MV2_COMM_WORLD_LOCAL_SIZE",
                        "PMI_LOCAL_SIZE", "SLURM_NTASKS_PER_NODE" };
    for (int i = 0; i < (int)(sizeof v / sizeof v[0]); i++) {
        const char *e = getenv(v[i]);
        if (e && atoi(e) > 0) return atoi(e);
    }
    return 1;
}
