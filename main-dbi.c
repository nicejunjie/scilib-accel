#include "frida-gum.h"

#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>


#include "utils.h"
#include "init.h"
#include "global.h"

#ifdef NVIDIA
#include "nvidia.h"
#endif

//to disable THP
#include <sys/prctl.h> 


GumInterceptor * interceptor;
gpointer *hook_address;

scilib_freplace scilib_farray[] = {
  INIT_FARRAY
};
int scilib_fsize = sizeof(scilib_farray) / sizeof(scilib_farray[0]);

/* ILP64 BLAS symbols: hooked only if the loaded BLAS exports them (NVPL LAPACK >= 0.4.0). */
scilib_freplace scilib_f64array[] = {
  INIT_F64ARRAY
};
int scilib_f64size = sizeof(scilib_f64array) / sizeof(scilib_f64array[0]);
gpointer *hook64_address;

char *exe_path;
int scilib_skip_flag; 

void scilib_elf_init(){

  get_exe_path(&exe_path);
  scilib_skip_flag = check_string(exe_path);
  if(scilib_skip_flag) return;

  scilib_init();

//  if (getpagesize() == 65536)  // 64K page, turn off THP 
  if (scilib_thpoff == 1) 
      prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);


#ifdef NVIDIA
  scilib_nvidia_init();
#endif

  hook_address = malloc(scilib_fsize * sizeof(gpointer));

  gum_init_embedded ();
  interceptor = gum_interceptor_obtain ();
  
  gum_interceptor_begin_transaction (interceptor);
  for( int i=0; i< scilib_fsize; i++) {
     if( !scilib_offload_func || in_str(scilib_farray[i].f0, scilib_offload_func)) {
         hook_address[i] = gum_find_function(scilib_farray[i].f0);
         gpointer newf = gum_find_function(scilib_farray[i].f1);
         if (hook_address[i] && newf) {
   //        g_print ("%s address = %p\n", scilib_farray[i].f0, hook_address[i]);
   //        g_print ("%s address = %p\n", scilib_farray[i].f1, newf);
             gum_interceptor_replace_fast(interceptor, hook_address[i], newf, 
                   (gpointer*)(&(scilib_farray[i].fptr)));
//           g_print ("ori ptr address %p\n",(scilib_farray[i].fptr));
        }
     }
     else
        hook_address[i] = NULL;
  }

  hook64_address = malloc(scilib_f64size * sizeof(gpointer));
  int n64 = 0;
  for( int i=0; i< scilib_f64size; i++) {
     hook64_address[i] = NULL;
     if( scilib_offload_func && !in_str(scilib_f64array[i].f0, scilib_offload_func)) continue;
     gpointer target = gum_find_function(scilib_f64array[i].f0);
     gpointer newf = gum_find_function(scilib_f64array[i].f1);
     if (target && newf) {
         gum_interceptor_replace_fast(interceptor, target, newf,
               (gpointer*)(&(scilib_f64array[i].fptr)));
         hook64_address[i] = target;
         n64++;
     }
  }
  DEBUG1(if (n64) fprintf(stderr, "scilib: hooked %d ILP64 BLAS entry points (*_64_)\n", n64));
  gum_interceptor_end_transaction (interceptor);

  return;
}


void scilib_elf_fini(){

  if(scilib_skip_flag) return;

  for( int i=0; i< scilib_fsize; i++) {
    if (hook_address[i]) gum_interceptor_revert(interceptor, hook_address[i]);
  }
  for( int i=0; i< scilib_f64size; i++) {
    if (hook64_address[i]) gum_interceptor_revert(interceptor, hook64_address[i]);
  }

  g_object_unref (interceptor);
  gum_deinit_embedded ();

#ifdef NVIDIA
  scilib_nvidia_fini();
#endif

  for( int i=0; i< scilib_fsize; i++) {
     if(scilib_farray[i].t0 > 1e-7)
       fprintf(stderr, "%10s time: total= %15.6f, compute= %15.6f, other= %15.6f\n", scilib_farray[i].f0, scilib_farray[i].t0, scilib_farray[i].t1, scilib_farray[i].t0-scilib_farray[i].t1) ;
  }

  extern void move_numa_print_stats();
  move_numa_print_stats();

  fflush(stderr);
  fflush(stdout);
  
  return;
}

__attribute__((section(".init_array"))) void *__init = scilib_elf_init;
__attribute__((section(".fini_array"))) void *__fini = scilib_elf_fini;
