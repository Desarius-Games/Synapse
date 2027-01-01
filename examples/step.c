#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "synapse.h"

int main(int argc, char **argv) {
    if (argc != 2) { return 2; }
    uint64_t handle = synapse_v1_open(0,42);
    assert(blood_last_trap_code() == 0 && handle);
    float loss = 0;
    int status = synapse_v1_step(handle,&loss);
    assert(blood_last_trap_code() == 0 && status == 0 && loss > 0);
    uint64_t step = 0;
    uint64_t size = synapse_v1_snapshot(handle,NULL,0,&step);
    assert(blood_last_trap_code() == 0 && size && step == 1);
    uint8_t *buffer = malloc(size);
    assert(buffer);
    uint64_t written = synapse_v1_snapshot(handle,buffer,size,&step);
    assert(blood_last_trap_code() == 0 && written == size && step == 1);
    FILE *file = fopen(argv[1],"wbx");
    if (!file) { perror("snapshot"); return 1; }
    int ok = fwrite(buffer,1,size,file) == size;
    if (fclose(file) != 0) { ok=0; }
    free(buffer);
    status = synapse_v1_close(handle);
    assert(blood_last_trap_code() == 0 && status == 0);
    status = synapse_v1_step(handle,&loss);
    assert(blood_last_trap_code() == 0 && status == -1);
    printf("CPU ABI v1 step %llu, loss %.7f, %llu bytes\n",
           (unsigned long long)step, loss, (unsigned long long)size);
    return ok ? 0 : 1;
}
