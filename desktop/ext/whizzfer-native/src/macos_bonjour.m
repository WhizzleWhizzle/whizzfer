// macOS native Bonjour / Local Network browser for Whizzfer Cluster (`_whizzfer._tcp`).
// Uses Apple's Network.framework (`nw_browser_t`) so macOS Local Network Privacy (TCC)
// triggers cleanly and PolicyDenied / waiting states are surfaced directly to the Desktop UI.

#import <Foundation/Foundation.h>
#import <Network/Network.h>
#import <dns_sd.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>

static dispatch_queue_t g_queue = nil;
static nw_browser_t g_browser = nil;
static NSMutableDictionary<NSString *, NSMutableDictionary *> *g_peers = nil;
static NSLock *g_lock = nil;
static BOOL g_running = NO;
static BOOL g_denied = NO;
static NSString *g_error = nil;

static NSString *ifaceTypeString(nw_interface_type_t t) {
    switch (t) {
        case nw_interface_type_wifi:     return @"wifi";
        case nw_interface_type_wired:    return @"wired";
        case nw_interface_type_cellular: return @"cellular";
        case nw_interface_type_loopback: return @"loopback";
        default:                         return @"other";
    }
}

static NSString *endpointKey(nw_endpoint_t ep) {
    if (!ep) return nil;
    const char *name = nw_endpoint_get_bonjour_service_name(ep);
    const char *type = nw_endpoint_get_bonjour_service_type(ep);
    const char *domain = nw_endpoint_get_bonjour_service_domain(ep);
    if (!name) return nil;
    return [NSString stringWithFormat:@"%s|%s|%s",
            name,
            type ? type : "_whizzfer._tcp",
            domain ? domain : "local."];
}

static NSMutableDictionary *peerDictFromResult(nw_browse_result_t result) {
    nw_endpoint_t ep = nw_browse_result_copy_endpoint(result);
    if (!ep) return nil;
    const char *cname = nw_endpoint_get_bonjour_service_name(ep);
    if (!cname) return nil;
    const char *ctype = nw_endpoint_get_bonjour_service_type(ep);
    const char *cdomain = nw_endpoint_get_bonjour_service_domain(ep);

    NSString *name = [NSString stringWithUTF8String:cname] ?: @"";
    NSString *type = ctype ? ([NSString stringWithUTF8String:ctype] ?: @"_whizzfer._tcp") : @"_whizzfer._tcp";
    NSString *domain = cdomain ? ([NSString stringWithUTF8String:cdomain] ?: @"local.") : @"local.";

    NSMutableArray<NSDictionary *> *interfaces = [NSMutableArray array];
    nw_browse_result_enumerate_interfaces(result, ^bool(nw_interface_t iface) {
        const char *iname = nw_interface_get_name(iface);
        NSString *nsName = iname ? ([NSString stringWithUTF8String:iname] ?: @"") : @"";
        NSString *nsType = ifaceTypeString(nw_interface_get_type(iface));
        [interfaces addObject:@{ @"name": nsName, @"type": nsType }];
        return true;
    });

    NSMutableDictionary<NSString *, NSString *> *txtMap = [NSMutableDictionary dictionary];
    nw_txt_record_t txt = nw_browse_result_copy_txt_record_object(result);
    if (txt) {
        nw_txt_record_apply(txt, ^bool(const char *key,
                                       nw_txt_record_find_key_t found,
                                       const uint8_t *value,
                                       size_t value_len) {
            if (!key) return true;
            NSString *nsKey = [NSString stringWithUTF8String:key];
            if (!nsKey) return true;
            if (found == nw_txt_record_find_key_non_empty_value && value && value_len > 0) {
                NSString *nsVal = [[NSString alloc] initWithBytes:value
                                                           length:value_len
                                                         encoding:NSUTF8StringEncoding];
                if (nsVal) {
                    txtMap[nsKey] = nsVal;
                }
            } else if (found == nw_txt_record_find_key_empty_value || found == nw_txt_record_find_key_no_value) {
                txtMap[nsKey] = @"";
            }
            return true;
        });
    }

    NSString *host = txtMap[@"host"];
    if (!host || host.length == 0) {
        NSString *cleanDom = [domain hasSuffix:@"."] ? [domain substringToIndex:domain.length - 1] : domain;
        host = [NSString stringWithFormat:@"%@.%@", name, cleanDom.length ? cleanDom : @"local"];
    }
    NSInteger port = 8093;
    if (txtMap[@"port"] && txtMap[@"port"].integerValue > 0) {
        port = txtMap[@"port"].integerValue;
    }

    NSMutableDictionary *entry = [NSMutableDictionary dictionaryWithDictionary:@{
        @"name": name,
        @"type": type,
        @"domain": domain,
        @"host": host,
        @"port": @(port),
        @"interfaces": interfaces,
        @"txt": txtMap,
    }];
    return entry;
}

int whizzfer_bonjour_start(void) {
    @autoreleasepool {
        static dispatch_once_t onceToken;
        dispatch_once(&onceToken, ^{
            g_lock = [[NSLock alloc] init];
            g_peers = [[NSMutableDictionary alloc] init];
            g_queue = dispatch_queue_create("com.whizzfer.bonjour", DISPATCH_QUEUE_SERIAL);
        });

        [g_lock lock];
        if (g_browser != nil) {
            [g_lock unlock];
            return 1;
        }
        g_denied = NO;
        g_error = nil;
        [g_peers removeAllObjects];

        nw_browse_descriptor_t desc = nw_browse_descriptor_create_bonjour_service("_whizzfer._tcp", NULL);
        if (!desc) {
            g_error = @"Failed to create Bonjour browse descriptor";
            [g_lock unlock];
            return 0;
        }
        nw_browse_descriptor_set_include_txt_record(desc, true);

        nw_parameters_t params = nw_parameters_create();
        nw_parameters_set_include_peer_to_peer(params, true);

        nw_browser_t browser = nw_browser_create(desc, params);
        if (!browser) {
            g_error = @"Failed to create NWBrowser";
            [g_lock unlock];
            return 0;
        }
        g_browser = browser;
        [g_lock unlock];

        nw_browser_set_queue(browser, g_queue);

        nw_browser_set_state_changed_handler(browser, ^(nw_browser_state_t state, nw_error_t error) {
            [g_lock lock];
            switch (state) {
                case nw_browser_state_ready:
                    g_running = YES;
                    g_denied = NO;
                    g_error = nil;
                    break;
                case nw_browser_state_waiting:
                case nw_browser_state_failed: {
                    g_running = (state == nw_browser_state_waiting);
                    if (error != nil) {
                        nw_error_domain_t dom = nw_error_get_error_domain(error);
                        int code = nw_error_get_error_code(error);
                        // kDNSServiceErr_PolicyDenied (-65570) or POSIX EPERM/EACCES indicate
                        // macOS Local Network Privacy TCC denial.
                        if ((dom == nw_error_domain_dns && code == kDNSServiceErr_PolicyDenied) ||
                            (dom == nw_error_domain_posix && (code == EPERM || code == EACCES))) {
                            g_denied = YES;
                            g_error = @"Local Network access was denied by macOS Privacy settings.";
                        } else {
                            g_error = [NSString stringWithFormat:@"NWBrowser error (domain=%d, code=%d)", (int)dom, code];
                        }
                    } else if (state == nw_browser_state_waiting) {
                        g_error = @"Waiting for local network availability.";
                    }
                    break;
                }
                case nw_browser_state_cancelled:
                    g_running = NO;
                    break;
                default:
                    break;
            }
            [g_lock unlock];
        });

        nw_browser_set_browse_results_changed_handler(browser, ^(nw_browse_result_t old_result,
                                                                 nw_browse_result_t new_result,
                                                                 bool batch_complete) {
            (void)batch_complete;
            [g_lock lock];
            if (old_result != nil && new_result == nil) {
                nw_endpoint_t ep = nw_browse_result_copy_endpoint(old_result);
                NSString *key = endpointKey(ep);
                if (key) {
                    [g_peers removeObjectForKey:key];
                }
            } else if (new_result != nil) {
                nw_endpoint_t ep = nw_browse_result_copy_endpoint(new_result);
                NSString *key = endpointKey(ep);
                NSMutableDictionary *entry = peerDictFromResult(new_result);
                if (key && entry) {
                    g_peers[key] = entry;
                }
            }
            [g_lock unlock];
        });

        nw_browser_start(browser);
        return 1;
    }
}

void whizzfer_bonjour_stop(void) {
    @autoreleasepool {
        if (!g_lock) return;
        [g_lock lock];
        nw_browser_t b = g_browser;
        g_browser = nil;
        g_running = NO;
        [g_peers removeAllObjects];
        [g_lock unlock];
        if (b) {
            nw_browser_cancel(b);
        }
    }
}

char *whizzfer_bonjour_poll_json(void) {
    @autoreleasepool {
        NSMutableDictionary *payload = [NSMutableDictionary dictionary];
        if (g_lock) {
            [g_lock lock];
            NSArray *sortedKeys = [[g_peers allKeys] sortedArrayUsingSelector:@selector(compare:)];
            NSMutableArray *list = [NSMutableArray arrayWithCapacity:sortedKeys.count];
            for (NSString *k in sortedKeys) {
                NSDictionary *item = g_peers[k];
                if (item) [list addObject:[item copy]];
            }
            payload[@"ok"] = @(YES);
            payload[@"supported"] = @(YES);
            payload[@"running"] = @(g_running);
            payload[@"denied"] = @(g_denied);
            payload[@"peers"] = list;
            if (g_error) {
                payload[@"error"] = g_error;
            }
            [g_lock unlock];
        } else {
            payload[@"ok"] = @(YES);
            payload[@"supported"] = @(YES);
            payload[@"running"] = @(NO);
            payload[@"denied"] = @(NO);
            payload[@"peers"] = @[];
        }

        NSError *err = nil;
        NSData *data = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&err];
        if (!data || err) {
            return strdup("{\"ok\":false,\"supported\":true,\"denied\":false,\"peers\":[],\"error\":\"json serialization failed\"}");
        }
        NSString *json = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
        const char *utf8 = json ? [json UTF8String] : "{\"ok\":true,\"denied\":false,\"peers\":[]}";
        return strdup(utf8);
    }
}

void whizzfer_bonjour_free_str(char *ptr) {
    if (ptr) {
        free(ptr);
    }
}
