package main

import "fmt"

// S1_RawDataPlace is the active Actor managing our raw, unstamped data.
// It listens to:
// 1. ingress: Where T1 (CSV Loader) blindly pushes new raw tokens.
// 2. requests: Where downstream transitions ask for the next available token.
func S1_RawDataPlace(ingress <-chan RawData, requests <-chan RawTokenRequest) {
	
	// Internal Memory: A private slice acting as a First-In-First-Out (FIFO) queue.
	// Only this Goroutine can touch this slice.
	var vault []RawData

	fmt.Println("[S1: Raw Data Place] Booted up and ready to hold raw vectors.")

	for {
		select {
		
		// EVENT A: The CSV Reader (T1) pushes a new raw vector into S1
		case newToken, ok := <-ingress:
			if !ok {
				// The CSV reader finished and closed the channel.
				// We don't shut down S1 immediately, because there might still be 
				// data in the vault waiting to be requested!
				ingress = nil // Setting it to nil stops this 'case' from firing again
				fmt.Println("[S1: Raw Data Place] Ingress closed. No more new data coming.")
				continue
			}
			
			// Store the new token at the end of our vault
			vault = append(vault, newToken)
			fmt.Printf("[S1: Raw Data Place] Stored new raw vector. Vault size: %d\n", len(vault))

		// EVENT B: A downstream Transition is asking for data
		case req := <-requests:
			if len(vault) == 0 {
				// The vault is empty. 
				// We check if the ingress channel is also dead. If so, S1 is totally finished.
				if ingress == nil {
					fmt.Println("[S1: Raw Data Place] Vault empty and ingress closed. Shutting down.")
					req.ReplyTo <- nil
					return // Kills the Goroutine
				}
				
				// Otherwise, we just tell the Transition "Not right now" (nil)
				req.ReplyTo <- nil
				continue
			}

			// We have data! 
			// 1. Grab the oldest token (index 0)
			oldestToken := vault[0]
			
			// 2. Remove it from the vault by slicing from index 1 to the end
			vault = vault[1:]
			
			// 3. Send it to the Transition
			req.ReplyTo <- &oldestToken
		}
	}
}